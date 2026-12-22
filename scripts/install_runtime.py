#!/usr/bin/env python3
import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import venv
import zipfile
from pathlib import Path
from platform import machine, mac_ver


APP_NAME = "Scenespy"
TORCH_VERSION = "2.5.1"
TORCHVISION_VERSION = "0.20.1"
CUDA_INDEX_URL = "https://download.pytorch.org/whl/cu121"
CPU_INDEX_URL = "https://download.pytorch.org/whl/cpu"
WINDOWS_FFMPEG_URL = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
WINDOWS_VC_REDIST_URL = "https://aka.ms/vs/17/release/vc_redist.x64.exe"
MACOS_FFMPEG_RELEASE = "b6.1.1"
MACOS_FFMPEG_ASSETS = {
    "arm64": {
        "ffmpeg": (
            "ffmpeg-darwin-arm64.gz",
            "8923876afa8db5585022d7860ec7e589af192f441c56793971276d450ed3bbfa",
        ),
        "ffprobe": (
            "ffprobe-darwin-arm64.gz",
            "d986a8ec7b030899fe66a8a288ed809a3543338705a3ce178cfb85869c5d80be",
        ),
    },
    "x64": {
        "ffmpeg": (
            "ffmpeg-darwin-x64.gz",
            "929b375c1182d956c51f7ac25e0b2b0411fb01f6f407aa15c9758efeb4242106",
        ),
        "ffprobe": (
            "ffprobe-darwin-x64.gz",
            "d4da574d6e2e197bd259b47d69cf262df9e312af24ad960444f6d806d3d4c186",
        ),
    },
}
CUDA_MIN_DRIVER_LINUX = (530, 30, 2)
CUDA_MIN_DRIVER_WINDOWS = (531, 14)
AI_PACK_PACKAGES = [
    "ultralytics==8.4.9",
    "mediapipe==0.10.21",
    "protobuf==4.25.8",
    "jax==0.7.1",
    "jaxlib==0.7.1",
    "transformers==4.57.3",
    "huggingface-hub==0.36.0",
    "tokenizers==0.22.2",
    "safetensors==0.8.0",
    "click==8.2.1",
    "onnxruntime==1.19.2",
    "silero-vad==6.2.3",
]
SEMANTIC_MODEL_ID = "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M"
DINO_MODEL_ID = "facebook/dinov2-small"
POSE_SEMANTIC_MODEL_URL = (
    "https://github.com/ultralytics/assets/releases/download/"
    "v8.4.0/yolo11n-pose.pt")
POSE_SEMANTIC_MODEL_SHA256 = (
    "869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0")


def configure_ai_installer_resources():
    """Keep dependency setup usable on low-resource computers and VMs."""
    threads = str(os.environ.get("SCENESPY_AI_INSTALL_THREADS") or "1")
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MAX_JOBS",
    ):
        os.environ.setdefault(name, threads)
    print(f"AI installer CPU threads: {threads}")


def user_data_dir():
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA") or Path.home()) / APP_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    return Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config")) / "scenespy"


def local_data_dir():
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA") or Path.home()) / APP_NAME
    return user_data_dir()


def runtime_dir():
    return Path(os.environ.get("SCENESPY_RUNTIME") or (local_data_dir() / "runtime"))


def ai_pack_dir():
    return Path(os.environ.get("SCENESPY_AI_PACK") or (local_data_dir() / "ai-pack"))


def platform_name():
    if sys.platform == "win32":
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    return "linux"


def platform_bin_dir():
    return runtime_dir() / "bin" / platform_name()


def venv_python(pack_dir):
    if sys.platform == "win32":
        return pack_dir / "Scripts" / "python.exe"
    return pack_dir / "bin" / "python"


def run(cmd):
    print("+", " ".join(str(part) for part in cmd), flush=True)
    subprocess.check_call([str(part) for part in cmd])


def command_output(cmd):
    return subprocess.check_output([str(part) for part in cmd], text=True).strip()


def command_exists(name):
    return shutil.which(name) is not None


def windows_system_dir():
    return Path(os.environ.get("SystemRoot") or r"C:\Windows") / "System32"


def windows_vc_runtime_present():
    if sys.platform != "win32":
        return True
    system_dir = windows_system_dir()
    required = ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll")
    return all((system_dir / name).exists() for name in required)


def ensure_windows_vc_runtime():
    if sys.platform != "win32":
        return
    if windows_vc_runtime_present():
        print("Microsoft Visual C++ runtime already available.")
        return

    downloads = local_data_dir() / "downloads"
    installer = downloads / "vc_redist.x64.exe"
    if not installer.exists():
        download_file(WINDOWS_VC_REDIST_URL, installer)

    print("Installing Microsoft Visual C++ Redistributable for PyTorch.")
    process = subprocess.run(
        [str(installer), "/install", "/quiet", "/norestart"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if process.returncode not in {0, 1638, 3010}:
        raise RuntimeError(
            "Microsoft Visual C++ Redistributable installer failed with "
            f"exit code {process.returncode}. Run install_runtime_windows.bat as Administrator and try again."
        )
    if process.returncode == 3010:
        print("Microsoft Visual C++ Redistributable requested a restart.")
    if not windows_vc_runtime_present():
        raise RuntimeError(
            "Microsoft Visual C++ runtime DLLs are still missing after installation. "
            "Restart Windows or install https://aka.ms/vs/17/release/vc_redist.x64.exe manually."
        )


def parse_driver_version(value):
    parts = []
    for chunk in str(value).strip().split("."):
        digits = "".join(ch for ch in chunk if ch.isdigit())
        if digits == "":
            break
        parts.append(int(digits))
    return tuple(parts)


def driver_at_least(found, required):
    padded_found = tuple(found) + (0,) * max(0, len(required) - len(found))
    padded_required = tuple(required) + (0,) * max(0, len(found) - len(required))
    return padded_found >= padded_required


def cuda_visible_devices_allows_cuda():
    value = os.environ.get("CUDA_VISIBLE_DEVICES")
    if value is None:
        return True
    normalized = value.strip().lower()
    return normalized not in {"", "-1", "none", "nodevfiles", "void"}


def nvidia_smi_gpu_rows(nvidia_smi):
    result = subprocess.run(
        [
            nvidia_smi,
            "--query-gpu=name,driver_version",
            "--format=csv,noheader,nounits",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=5,
    )
    if result.returncode != 0:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def has_nvidia_cuda():
    if sys.platform not in {"win32", "linux"}:
        return False
    if not cuda_visible_devices_allows_cuda():
        print("CUDA_VISIBLE_DEVICES disables CUDA; using CPU PyTorch.")
        return False
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return False
    try:
        rows = nvidia_smi_gpu_rows(nvidia_smi)
        if not rows:
            return False
        required = CUDA_MIN_DRIVER_WINDOWS if sys.platform == "win32" else CUDA_MIN_DRIVER_LINUX
        for row in rows:
            parts = [part.strip() for part in row.rsplit(",", 1)]
            driver = parse_driver_version(parts[-1] if parts else "")
            if driver and driver_at_least(driver, required):
                gpu_name = parts[0] if len(parts) > 1 else "NVIDIA GPU"
                print(f"CUDA-capable GPU detected: {gpu_name}, driver {'.'.join(map(str, driver))}")
                return True
        print(
            "NVIDIA GPU detected, but the driver is too old for the bundled "
            f"CUDA 12.1 PyTorch wheels. Required driver: {'.'.join(map(str, required))}+."
        )
        return False
    except Exception:
        return False


def selected_torch_mode(requested):
    if requested != "auto":
        return requested
    if sys.platform in {"win32", "linux"} and has_nvidia_cuda():
        return "cuda"
    return "cpu"


def torch_index_url(mode, system=None):
    """Return the wheel index used by the current operating system."""
    system = system or sys.platform
    # Official macOS PyTorch wheels are published on PyPI, not in the
    # Linux/Windows CPU wheel index. The regular wheels include MPS support on
    # compatible Apple Silicon machines.
    if system == "darwin":
        return None
    return CUDA_INDEX_URL if mode == "cuda" else CPU_INDEX_URL


def torch_versions():
    if sys.platform == "darwin" and machine().lower() in {"x86_64", "amd64"}:
        return "2.2.2", "0.17.2"
    return TORCH_VERSION, TORCHVISION_VERSION


def macos_intel():
    return sys.platform == "darwin" and machine().lower() in {"x86_64", "amd64"}


def macos_major_version():
    if sys.platform != "darwin":
        return None
    version = mac_ver()[0]
    try:
        return int(str(version).split(".", 1)[0])
    except Exception:
        return None


def mediapipe_supported():
    major = macos_major_version()
    return sys.platform != "darwin" or major is None or major >= 13


def ai_pack_packages():
    if not mediapipe_supported():
        return [
            "ultralytics==8.4.9",
            "transformers==4.57.3",
            "huggingface-hub==0.36.0",
            "tokenizers==0.22.2",
            "safetensors==0.8.0",
            "click==8.2.1",
            "onnxruntime==1.19.2",
            "silero-vad==6.2.3",
        ]
    return AI_PACK_PACKAGES


def ensure_semantic_model(py, pack_dir):
    """Install the semantic model ahead of time; analysis stays offline."""
    target = pack_dir / "models" / "tinyclip-8m16"
    if ((target / "config.json").is_file() and
            (any(target.glob("model*.safetensors")) or
             any(target.glob("pytorch_model*.bin")))):
        print(f"Semantic scene model is already installed: {target}")
        return
    target.mkdir(parents=True, exist_ok=True)
    code = (
        "from huggingface_hub import snapshot_download; import sys; "
        f"snapshot_download({SEMANTIC_MODEL_ID!r}, local_dir=sys.argv[1], "
        "allow_patterns=['config.json','preprocessor_config.json',"
        "'model.safetensors'])"
    )
    print("Installing semantic scene model.")
    run([py, "-c", code, target])


def verify_visual_models(py, pack_dir):
    """Load every visual checkpoint once so broken installs fail early."""
    semantic = pack_dir / "models" / "tinyclip-8m16"
    dino = pack_dir / "models" / "dinov2-small"
    code = r"""
import gc
import sys
from transformers import CLIPVisionModelWithProjection, Dinov2Model

semantic, dino = sys.argv[1:3]
model = CLIPVisionModelWithProjection.from_pretrained(
    semantic, local_files_only=True)
del model
gc.collect()
model = Dinov2Model.from_pretrained(dino, local_files_only=True)
del model
gc.collect()
print("Verified TinyCLIP and DINOv2 checkpoints")
"""
    run([py, "-c", code, semantic, dino])


def remove_redundant_model_files(pack_dir):
    """Discard a legacy duplicate only after model validation succeeded."""
    root = pack_dir / "models" / "tinyclip-8m16"
    safe_weights = root / "model.safetensors"
    legacy_weights = root / "pytorch_model.bin"
    if safe_weights.is_file() and legacy_weights.is_file():
        legacy_weights.unlink()
        print(f"Removed redundant TinyCLIP checkpoint: {legacy_weights}")


def ensure_dino_model(py, pack_dir):
    """Install the compact object/shape backbone for offline analysis."""
    target = pack_dir / "models" / "dinov2-small"
    if ((target / "config.json").is_file() and
            (any(target.glob("model*.safetensors")) or
             any(target.glob("pytorch_model*.bin")))):
        print(f"DINOv2 object model is already installed: {target}")
        return
    target.mkdir(parents=True, exist_ok=True)
    code = (
        "from huggingface_hub import snapshot_download; import sys; "
        f"snapshot_download({DINO_MODEL_ID!r}, local_dir=sys.argv[1], "
        "allow_patterns=['config.json','preprocessor_config.json',"
        "'model.safetensors'])"
    )
    print("Installing DINOv2 object and shape model.")
    run([py, "-c", code, target])


def write_installed_torch_constraints(py, target):
    code = (
        "from importlib.metadata import version; "
        "print('torch==' + version('torch')); "
        "print('torchvision==' + version('torchvision'))"
    )
    constraints = command_output([py, "-c", code]) + "\n"
    if macos_intel():
        constraints += "numpy==1.26.4\nopencv-python==4.8.1.78\nopencv-contrib-python==4.8.1.78\n"
    target.write_text(constraints, encoding="utf-8")


def installed_torch_info(py):
    code = r"""
import json
try:
    import torch
    import torchvision
    print(json.dumps({
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "torch_cuda": bool(getattr(torch.version, "cuda", None)),
        "cuda_available": bool(torch.cuda.is_available()),
    }))
except Exception:
    print("{}")
"""
    try:
        output = command_output([py, "-c", code])
        return json.loads(output or "{}")
    except Exception:
        return {}


def version_matches(installed, expected):
    return str(installed or "").split("+", 1)[0] == expected


def installed_torch_matches(py, torch_mode):
    info = installed_torch_info(py)
    torch_version, torchvision_version = torch_versions()
    if not (
        version_matches(info.get("torch"), torch_version)
        and version_matches(info.get("torchvision"), torchvision_version)
    ):
        return False
    if torch_mode == "cuda":
        return bool(info.get("torch_cuda"))
    return not bool(info.get("torch_cuda"))


def python_executable_works(py):
    if not py.exists():
        return False
    try:
        subprocess.check_call([str(py), "-c", "import sys"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception:
        return False


def install_torch_packages(py, torch_mode, force=False):
    torch_version, torchvision_version = torch_versions()
    cmd = [
        py,
        "-m",
        "pip",
        "install",
        "--no-cache-dir",
    ]
    if force:
        cmd.append("--force-reinstall")
    else:
        cmd.append("--upgrade")
    if macos_intel():
        cmd.append("numpy<2")
    cmd.extend([
        f"torch=={torch_version}",
        f"torchvision=={torchvision_version}",
    ])
    index_url = torch_index_url(torch_mode)
    if index_url:
        cmd.extend(["--index-url", index_url])
    run(cmd)


def ensure_ai_pack(torch_mode):
    pack_dir = ai_pack_dir()
    py = venv_python(pack_dir)
    if not python_executable_works(py):
        print(f"Creating Scenespy AI environment: {pack_dir}")
        pack_dir.parent.mkdir(parents=True, exist_ok=True)
        venv.EnvBuilder(
            with_pip=True,
            clear=True,
            symlinks=sys.platform != "win32",
        ).create(pack_dir)

    print("Installing AI packages for face analysis and semantic scene search.")
    run([py, "-m", "pip", "install", "--upgrade", "pip"])
    if installed_torch_matches(py, torch_mode):
        torch_version, _ = torch_versions()
        print(f"PyTorch {torch_version} for {torch_mode.upper()} is already installed.")
    else:
        install_torch_packages(py, torch_mode, force=False)
        if not installed_torch_matches(py, torch_mode):
            print("Existing PyTorch build did not match the requested mode; reinstalling it.")
            install_torch_packages(py, torch_mode, force=True)
    if macos_intel():
        run([
            py,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "numpy==1.26.4",
            "opencv-python==4.8.1.78",
            "opencv-contrib-python==4.8.1.78",
        ])
    with tempfile.TemporaryDirectory(prefix="scenespy-ai-constraints-") as tmp_name:
        constraints = Path(tmp_name) / "constraints.txt"
        write_installed_torch_constraints(py, constraints)
        run([py, "-m", "pip", "install", "--no-cache-dir", "-c", constraints, *ai_pack_packages()])

    ensure_semantic_model(py, pack_dir)
    ensure_dino_model(py, pack_dir)
    ensure_pose_semantic_model(pack_dir)
    verify_visual_models(py, pack_dir)
    remove_redundant_model_files(pack_dir)

    imports = (
        "import torch, torchvision, ultralytics, transformers, onnxruntime, silero_vad; "
        "from silero_vad import load_silero_vad; "
        "vad = load_silero_vad(onnx=True); "
        "vad.reset_states(); "
    )
    if mediapipe_supported():
        imports += "import mediapipe; "
    else:
        print("MediaPipe is skipped on macOS before 13. Detect faces will run without landmark validation.")
    code = imports + (
        "print('torch', torch.__version__); "
        "print('torchvision', torchvision.__version__); "
        "print('cuda', torch.cuda.is_available())"
    )
    run([py, "-c", code])
    if torch_mode == "cuda":
        run([py, "-c", "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"])


def ensure_ai_pack_with_fallback(requested_mode):
    torch_mode = selected_torch_mode(requested_mode)
    if requested_mode == "auto" and torch_mode == "cuda":
        try:
            ensure_ai_pack("cuda")
            return "cuda"
        except Exception as exc:
            print(f"CUDA PyTorch install failed, falling back to CPU PyTorch: {exc}")
            ensure_ai_pack("cpu")
            return "cpu"
    ensure_ai_pack(torch_mode)
    return torch_mode


def download_file(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading: {url}")
    with urllib.request.urlopen(url) as response, open(target, "wb") as output:
        shutil.copyfileobj(response, output)


def verify_sha256(path, expected):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest().lower()
    if actual != expected.lower():
        raise RuntimeError(
            f"SHA-256 verification failed for {Path(path).name}: "
            f"expected {expected}, got {actual}."
        )


def ensure_pose_semantic_model(pack_dir):
    target = pack_dir / "models" / "yolo11n-pose.pt"
    if target.is_file():
        try:
            verify_sha256(target, POSE_SEMANTIC_MODEL_SHA256)
            print(f"Multiperson composition model is already installed: {target}")
            return
        except RuntimeError:
            target.unlink()
    temporary = target.with_suffix(".download")
    try:
        download_file(POSE_SEMANTIC_MODEL_URL, temporary)
        verify_sha256(temporary, POSE_SEMANTIC_MODEL_SHA256)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def install_ffmpeg_windows():
    dest = platform_bin_dir()
    ffmpeg = dest / "ffmpeg.exe"
    ffprobe = dest / "ffprobe.exe"
    if ffmpeg.exists() and ffprobe.exists():
        print(f"FFmpeg already installed: {dest}")
        return

    with tempfile.TemporaryDirectory(prefix="scenespy-ffmpeg-") as tmp_name:
        tmp = Path(tmp_name)
        archive = tmp / "ffmpeg-release-essentials.zip"
        download_file(WINDOWS_FFMPEG_URL, archive)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(tmp)
        roots = [p for p in tmp.iterdir() if p.is_dir() and (p / "bin" / "ffmpeg.exe").exists()]
        if not roots:
            raise RuntimeError("Downloaded FFmpeg archive did not contain ffmpeg.exe.")
        src = roots[0]
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("ffmpeg.exe", "ffprobe.exe"):
            shutil.copy2(src / "bin" / name, dest / name)
        for name in ("LICENSE", "README.txt"):
            source = src / name
            if source.exists():
                shutil.copy2(source, dest / f"FFMPEG-{name}")


def install_ffmpeg_macos_static():
    dest = platform_bin_dir()
    ffmpeg = dest / "ffmpeg"
    ffprobe = dest / "ffprobe"
    if ffmpeg.exists() and ffprobe.exists():
        print(f"FFmpeg already installed: {dest}")
        return

    arch = "arm64" if machine().lower() in {"arm64", "aarch64"} else "x64"
    assets = MACOS_FFMPEG_ASSETS[arch]
    base_url = (
        "https://github.com/eugeneware/ffmpeg-static/releases/download/"
        f"{MACOS_FFMPEG_RELEASE}"
    )
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="scenespy-ffmpeg-") as tmp_name:
        tmp = Path(tmp_name)
        for name, (asset, expected_sha256) in assets.items():
            archive = tmp / asset
            download_file(f"{base_url}/{asset}", archive)
            verify_sha256(archive, expected_sha256)
            target = dest / name
            with gzip.open(archive, "rb") as source, open(target, "wb") as output:
                shutil.copyfileobj(source, output)
            target.chmod(target.stat().st_mode | 0o755)


def install_ffmpeg_package_manager():
    if command_exists("ffmpeg") and command_exists("ffprobe"):
        print("FFmpeg and FFprobe are already available in PATH.")
        install_ffmpeg_runtime_links()
        return
    if sys.platform == "darwin" and command_exists("brew"):
        run(["brew", "install", "ffmpeg"])
        install_ffmpeg_runtime_links()
        return
    if sys.platform.startswith("linux"):
        if command_exists("apt"):
            run(["sudo", "apt", "update"])
            run(["sudo", "apt", "install", "-y", "ffmpeg"])
            install_ffmpeg_runtime_links()
            return
        if command_exists("dnf"):
            run(["sudo", "dnf", "install", "-y", "ffmpeg"])
            install_ffmpeg_runtime_links()
            return
        if command_exists("pacman"):
            run(["sudo", "pacman", "-S", "--needed", "ffmpeg"])
            install_ffmpeg_runtime_links()
            return
    raise RuntimeError("Could not install FFmpeg automatically on this OS.")


def install_ffmpeg_runtime_links():
    dest = platform_bin_dir()
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("ffmpeg", "ffprobe"):
        source_name = f"{name}.exe" if sys.platform == "win32" else name
        source = shutil.which(source_name) or shutil.which(name)
        if not source:
            raise RuntimeError(f"{name} was not found after installation.")
        target = dest / source_name
        if target.exists():
            continue
        try:
            target.symlink_to(Path(source).resolve())
        except Exception:
            shutil.copy2(source, target)
        try:
            target.chmod(target.stat().st_mode | 0o111)
        except Exception:
            pass
    print(f"FFmpeg runtime launchers are available in: {dest}")


def ensure_ffmpeg():
    print("Installing FFmpeg and FFprobe.")
    if runtime_executable("ffmpeg") and runtime_executable("ffprobe"):
        print(f"FFmpeg already installed: {platform_bin_dir()}")
        return
    if sys.platform == "win32":
        install_ffmpeg_windows()
    elif sys.platform == "darwin":
        try:
            install_ffmpeg_package_manager()
        except Exception as exc:
            print(f"Package manager FFmpeg install failed, using static macOS binaries: {exc}")
            install_ffmpeg_macos_static()
    else:
        install_ffmpeg_package_manager()


def runtime_executable(name):
    for filename in (f"{name}.exe", name) if sys.platform == "win32" else (name,):
        candidate = platform_bin_dir() / filename
        if candidate.exists():
            return candidate
    found = shutil.which(name)
    if found:
        return Path(found)
    return None


def verify_ffmpeg():
    ffmpeg = runtime_executable("ffmpeg")
    ffprobe = runtime_executable("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("FFmpeg/FFprobe verification failed: executables were not found.")
    command_output([ffmpeg, "-version"])
    command_output([ffprobe, "-version"])
    print(f"Verified FFmpeg: {ffmpeg}")
    print(f"Verified FFprobe: {ffprobe}")


def parse_args():
    parser = argparse.ArgumentParser(description="Install Scenespy runtime dependencies.")
    parser.add_argument(
        "--torch-mode",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Choose PyTorch CPU, CUDA, or auto-detect.",
    )
    parser.add_argument("--skip-ffmpeg", action="store_true", help="Do not install FFmpeg/FFprobe.")
    parser.add_argument("--skip-ai", action="store_true", help="Do not install optional face/semantic AI packages.")
    return parser.parse_args()


def main():
    args = parse_args()
    torch_mode = selected_torch_mode(args.torch_mode)
    print("Scenespy runtime installer")
    print(f"Runtime folder: {runtime_dir()}")
    print(f"AI folder: {ai_pack_dir()}")
    print(f"Selected PyTorch mode: {torch_mode}")
    if not args.skip_ffmpeg:
        ensure_ffmpeg()
        verify_ffmpeg()
    if not args.skip_ai:
        configure_ai_installer_resources()
        ensure_windows_vc_runtime()
        torch_mode = ensure_ai_pack_with_fallback(args.torch_mode)
        print(f"Installed PyTorch mode: {torch_mode}")
    print("Scenespy runtime dependencies installed.")
    print("Restart Scenespy before using the installed components.")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(f"Install failed with exit code {exc.returncode}", file=sys.stderr)
        sys.exit(exc.returncode or 1)
    except Exception as exc:
        print(f"Install failed: {exc}", file=sys.stderr)
        sys.exit(1)
