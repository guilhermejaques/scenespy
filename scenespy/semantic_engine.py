"""Optional, local semantic image encoder used by Search Engine.

The model lives in the separately installed AI pack.  Importing this module
never imports PyTorch/Transformers and a missing model is a normal, supported
state: callers retain the numerical visual-search fallback.
"""

from __future__ import annotations

import os
import gc
from pathlib import Path

import cv2
import numpy as np

from . import shared


SEMANTIC_MODEL_ID = "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M"
SEMANTIC_MODEL_VERSION = "tinyclip-8m16-yfcc15m-v1"
POSE_SEMANTIC_MODEL_VERSION = "yolo11n-pose-v8.4.0"
DINO_MODEL_ID = "facebook/dinov2-small"
DINO_MODEL_VERSION = "dinov2-small-p14-v1"


def semantic_model_path():
    override = os.environ.get("SCENESPY_SEMANTIC_MODEL")
    if override:
        return Path(override).expanduser().resolve()
    return Path(shared.AI_PACK_DIR, "models", "tinyclip-8m16")


def semantic_model_available():
    root = semantic_model_path()
    return root.is_dir() and (root / "config.json").is_file()


def pose_semantic_model_path():
    return Path(shared.AI_PACK_DIR, "models", "yolo11n-pose.pt")


def pose_semantic_model_available():
    return pose_semantic_model_path().is_file()


def dino_model_path():
    override = os.environ.get("SCENESPY_DINO_MODEL")
    if override:
        return Path(override).expanduser().resolve()
    return Path(shared.AI_PACK_DIR, "models", "dinov2-small")


def dino_model_available():
    root = dino_model_path()
    return (root.is_dir() and (root / "config.json").is_file() and
            (any(root.glob("model*.safetensors")) or
             any(root.glob("pytorch_model*.bin"))))


def _torch_device(acceleration, torch):
    requested = str(acceleration or "cpu").lower()
    if requested == "nvidia" and torch.cuda.is_available():
        return "cuda"
    if requested in {"apple", "mps"}:
        mps = getattr(getattr(torch, "backends", None), "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    return "cpu"


def _release_torch_device(torch, device):
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps":
        empty = getattr(getattr(torch, "mps", None), "empty_cache", None)
        if empty:
            empty()


class SemanticEncoder:
    """Bounded-batch TinyCLIP image encoder with explicit resource cleanup."""

    def __init__(self, acceleration="cpu"):
        if not semantic_model_available() or not shared._ensure_torch():
            raise RuntimeError("The optional semantic model is unavailable")
        # Imports remain lazy so the base application starts without the AI
        # pack and without paying the Transformers import cost.
        from transformers import (CLIPImageProcessor,
                                  CLIPVisionModelWithProjection)

        self.torch = shared.torch
        self.device = _torch_device(acceleration, self.torch)
        root = str(semantic_model_path())
        self.processor = CLIPImageProcessor.from_pretrained(
            root, local_files_only=True, use_fast=False)
        # Load only the 8M-parameter vision tower. The text tower is unused
        # by this feature and would needlessly retain roughly three times as
        # many model parameters during analysis.
        self.model = CLIPVisionModelWithProjection.from_pretrained(
            root, local_files_only=True).eval().to(self.device)
        if self.device == "cpu":
            self.torch.set_num_threads(max(
                1, min(4, (os.cpu_count() or 1))))
        self.batch_size = 48 if self.device == "cuda" else 8

    def encode(self, frames, progress_cb=None, stop_cb=None):
        """Return normalized float32 embeddings for BGR numpy frames."""
        vectors = []
        total = len(frames)
        for start in range(0, total, self.batch_size):
            if stop_cb and stop_cb():
                return np.empty((0, 0), dtype=np.float32)
            batch = frames[start:start + self.batch_size]
            rgb = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in batch]
            inputs = self.processor(images=rgb, return_tensors="pt")
            pixels = inputs["pixel_values"].to(self.device)
            with self.torch.inference_mode():
                encoded = self.model(pixel_values=pixels).image_embeds
            encoded = self.torch.nn.functional.normalize(
                encoded.float(), dim=-1)
            vectors.append(encoded.cpu().numpy())
            if progress_cb:
                progress_cb(min(total, start + len(batch)), total)
        if not vectors:
            return np.empty((0, 0), dtype=np.float32)
        return np.concatenate(vectors).astype(np.float32, copy=False)

    def encode_spatial(self, frames, stop_cb=None):
        """Encode coarse spatial layout from the vision transformer's patches.

        Global CLIP embeddings intentionally discard much of an object's
        position.  Similar-scene search also needs composition, so retain a
        compact 2x2 layout plus a protected centre region.  Every component
        uses the model's learned projection and is normalized before fusion;
        background colour cannot dominate merely because it occupies more
        pixels.
        """
        vectors = []
        for start in range(0, len(frames), self.batch_size):
            if stop_cb and stop_cb():
                return np.empty((0, 0), dtype=np.float32)
            batch = frames[start:start + self.batch_size]
            rgb = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in batch]
            inputs = self.processor(images=rgb, return_tensors="pt")
            pixels = inputs["pixel_values"].to(self.device)
            with self.torch.inference_mode():
                output = self.model(pixel_values=pixels)
                tokens = output.last_hidden_state[:, 1:, :]
                side = int(round(tokens.shape[1] ** .5))
                grid = tokens.reshape(
                    tokens.shape[0], side, side, tokens.shape[-1])
                middle = max(1, side // 2)
                margin = max(1, side // 4)
                regions = [
                    grid[:, :middle, :middle],
                    grid[:, :middle, middle:],
                    grid[:, middle:, :middle],
                    grid[:, middle:, middle:],
                    grid[:, margin:side - margin, margin:side - margin],
                ]
                projected = [
                    self.model.visual_projection(
                        self.model.vision_model.post_layernorm(
                            region.mean(dim=(1, 2))))
                    for region in regions
                ]
                components = [output.image_embeds] + projected
                components = [
                    self.torch.nn.functional.normalize(
                        component.float(), dim=-1)
                    for component in components
                ]
                encoded = self.torch.cat(components, dim=-1)
                encoded = self.torch.nn.functional.normalize(
                    encoded, dim=-1)
            vectors.append(encoded.cpu().numpy())
        if not vectors:
            return np.empty((0, 0), dtype=np.float32)
        return np.concatenate(vectors).astype(np.float32, copy=False)

    def close(self):
        self.model = None
        self.processor = None
        _release_torch_device(self.torch, self.device)

    def __enter__(self):
        return self

    def __exit__(self, _type, _value, _traceback):
        self.close()


class PoseSemanticEncoder:
    """Candidate-only multiperson composition encoder."""

    def __init__(self, acceleration="cpu"):
        yolo = shared._ensure_yolo()
        if (yolo is None or not shared._ensure_torch() or
                not pose_semantic_model_available()):
            raise RuntimeError("The optional multiperson pose model is unavailable")
        self.torch = shared.torch
        requested = str(acceleration or "cpu").lower()
        self.device = "cpu"
        if requested == "nvidia" and self.torch.cuda.is_available():
            self.device = 0
        elif requested in {"apple", "mps"}:
            mps = getattr(getattr(self.torch, "backends", None), "mps", None)
            if mps is not None and mps.is_available():
                self.device = "mps"
        self.model = yolo(str(pose_semantic_model_path()))
        self.batch_size = 16 if self.device == 0 else 8

    def encode(self, frames, stop_cb=None):
        vectors = []
        for start in range(0, len(frames), self.batch_size):
            if stop_cb and stop_cb():
                return np.empty((0, 0), dtype=np.float32)
            outputs = self.model.embed(
                source=frames[start:start + self.batch_size], imgsz=640,
                verbose=False, device=self.device)
            values = np.stack([
                output.detach().cpu().numpy().reshape(-1)
                for output in outputs]).astype(np.float32)
            values /= np.maximum(
                np.linalg.norm(values, axis=1, keepdims=True), 1e-9)
            vectors.append(values)
        return (np.concatenate(vectors) if vectors else
                np.empty((0, 0), dtype=np.float32))

    def close(self):
        self.model = None
        if self.device == 0 and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
        elif self.device == "mps":
            empty = getattr(getattr(self.torch, "mps", None), "empty_cache", None)
            if empty:
                empty()

    def __enter__(self):
        return self

    def __exit__(self, _type, _value, _traceback):
        self.close()


class DinoVisualEncoder:
    """Bounded DINOv2 encoder retaining global and local visual features."""

    def __init__(self, acceleration="cpu"):
        if not dino_model_available() or not shared._ensure_torch():
            raise RuntimeError("The optional DINOv2 visual model is unavailable")
        from transformers import AutoImageProcessor, Dinov2Model

        self.torch = shared.torch
        self.device = _torch_device(acceleration, self.torch)
        root = str(dino_model_path())
        self.processor = AutoImageProcessor.from_pretrained(
            root, local_files_only=True, use_fast=False)
        self.model = Dinov2Model.from_pretrained(
            root, local_files_only=True).eval().to(self.device)
        if self.device == "cpu":
            self.torch.set_num_threads(max(
                1, min(4, (os.cpu_count() or 1))))
        # DINOv2-S/14 at 518px is intentionally conservative on CPU/RAM.
        self.batch_size = 12 if self.device == "cuda" else (
            6 if self.device == "mps" else 2)

    def encode_views(self, frames, progress_cb=None, stop_cb=None):
        """Return normalized [frame, view, feature] descriptors.

        View zero is the global CLS token. Remaining views form a 2x2/3x3
        spatial pyramid plus a protected centre. Cross-view comparison can
        follow an object across position and scale while the global feature
        protects scene meaning.
        """
        vectors = []
        total = len(frames)
        for start in range(0, total, self.batch_size):
            if stop_cb and stop_cb():
                return np.empty((0, 0, 0), dtype=np.float32)
            batch = frames[start:start + self.batch_size]
            rgb = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in batch]
            inputs = self.processor(images=rgb, return_tensors="pt")
            pixels = inputs["pixel_values"].to(self.device)
            with self.torch.inference_mode():
                output = self.model(pixel_values=pixels)
                tokens = output.last_hidden_state
                global_view = tokens[:, 0]
                patches = tokens[:, 1:]
                side = int(round(patches.shape[1] ** .5))
                grid = patches.reshape(
                    patches.shape[0], side, side, patches.shape[-1])
                regions = []
                for divisions in (2, 3):
                    edges = np.linspace(
                        0, side, divisions + 1).round().astype(int)
                    for row in range(divisions):
                        for column in range(divisions):
                            regions.append(grid[
                                :, edges[row]:edges[row + 1],
                                edges[column]:edges[column + 1]
                            ].mean(dim=(1, 2)))
                margin = max(1, side // 4)
                regions.append(grid[
                    :, margin:side - margin,
                    margin:side - margin].mean(dim=(1, 2)))
                combined = self.torch.stack(
                    [global_view] + regions, dim=1).float()
                combined = self.torch.nn.functional.normalize(
                    combined, dim=-1)
            vectors.append(combined.cpu().numpy())
            del inputs, pixels, output, tokens, patches, grid, combined
            if progress_cb:
                progress_cb(min(total, start + len(batch)), total)
        if not vectors:
            return np.empty((0, 0, 0), dtype=np.float32)
        return np.concatenate(vectors).astype(np.float32, copy=False)

    def close(self):
        self.model = None
        self.processor = None
        _release_torch_device(self.torch, self.device)

    def __enter__(self):
        return self

    def __exit__(self, _type, _value, _traceback):
        self.close()
