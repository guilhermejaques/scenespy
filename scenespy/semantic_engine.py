"""Optional, local semantic image encoder used by Search Engine.

The model lives in the separately installed AI pack.  Importing this module
never imports PyTorch/Transformers and a missing model is a normal, supported
state: callers retain the numerical visual-search fallback.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from . import shared


SEMANTIC_MODEL_ID = "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M"
SEMANTIC_MODEL_VERSION = "tinyclip-8m16-yfcc15m-v1"
POSE_SEMANTIC_MODEL_VERSION = "yolo11n-pose-v8.4.0"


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
        self.device = "cpu"
        requested = str(acceleration or "cpu").lower()
        if requested == "nvidia" and self.torch.cuda.is_available():
            self.device = "cuda"
        elif requested in {"apple", "mps"}:
            mps = getattr(getattr(self.torch, "backends", None), "mps", None)
            if mps is not None and mps.is_available():
                self.device = "mps"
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

    def close(self):
        self.model = None
        self.processor = None
        if self.device == "cuda" and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
        elif self.device == "mps":
            empty = getattr(getattr(self.torch, "mps", None), "empty_cache", None)
            if empty:
                empty()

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
