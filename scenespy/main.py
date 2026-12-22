import os
import sys

from .shared import (AI_PACK_DIR, _ensure_mediapipe, _ensure_torch, _ensure_yolo,
                     configure_linux_virtual_machine_graphics,
                     install_crash_logging, mediapipe_required,
                     runtime_import_error_message, single_instance,
                     validate_runtime_dependencies)


def _runtime_selftest():
    print(f"AI pack folder: {AI_PACK_DIR}")
    checks = [("torch", _ensure_torch), ("ultralytics", lambda: _ensure_yolo() is not None)]
    if mediapipe_required():
        checks.append(("mediapipe", lambda: _ensure_mediapipe() is not None))
    failed = False
    for name, check in checks:
        ok = bool(check())
        print(f"{name}: {'ok' if ok else 'failed'}")
        failed = failed or not ok
        if not ok and runtime_import_error_message(name):
            print(runtime_import_error_message(name), file=sys.stderr)
    raise SystemExit(1 if failed else 0)


def _restoration_selftest():
    """Exercise the non-AI numerical runtime included in every app build."""
    import cv2
    import numpy as np

    from .reconstruction_audio import spectral_fingerprint, WINDOW_SAMPLES
    from .reconstruction_engine import descriptor_similarity, frame_descriptor

    frame = np.zeros((90, 160, 3), dtype=np.uint8)
    cv2.rectangle(frame, (18, 12), (92, 75), (40, 180, 230), -1)
    descriptor = frame_descriptor(frame)
    if descriptor.shape[0] != 24:
        raise RuntimeError("Restoration visual descriptor self-test failed")
    mirrored = frame_descriptor(cv2.flip(frame, 1))
    if descriptor_similarity(descriptor, mirrored) < .99:
        raise RuntimeError("Restoration mirror matching self-test failed")
    samples = np.sin(
        2 * np.pi * 220 * np.arange(WINDOW_SAMPLES) / 8000.0).astype(
            np.float32)
    if not np.isfinite(spectral_fingerprint(samples)).all():
        raise RuntimeError("Restoration audio fingerprint self-test failed")


def _packaged_app_selftest():
    """Validate bundled modules and resources without opening the interface."""
    from pathlib import Path

    import PySide6

    from . import qt_app

    assets = Path(qt_app.__file__).parent / "assets"
    required = (
        assets / "fonts" / "JetBrainsMono-Regular.ttf",
        assets / "images" / "app-icon.png",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError("Missing packaged resources: " + ", ".join(missing))
    _restoration_selftest()
    print(f"Scenespy packaged application self-test passed with Qt {PySide6.__version__}.")


def main():
    install_crash_logging()
    configure_linux_virtual_machine_graphics()
    if os.environ.get("SCENESPY_RUNTIME_SELFTEST") == "1":
        _runtime_selftest()
    if os.environ.get("SCENESPY_PACKAGE_SELFTEST") == "1":
        _packaged_app_selftest()
        raise SystemExit(0)
    from PySide6.QtWidgets import QMessageBox
    from .qt_app import ScenespyApp, create_application
    application = create_application(sys.argv)
    if os.environ.get("SCENESPY_APP_SELFTEST") == "1":
        # Exercise the frozen Qt application, plugins, bundled resources and
        # main-window construction without requiring FFmpeg or a display. The
        # release jobs run this before an installer can be published.
        window = ScenespyApp()
        _restoration_selftest()
        if window.menuBar().isNativeMenuBar():
            print("Application self-test failed: native menu bar is enabled.",
                  file=sys.stderr)
            raise SystemExit(1)
        print("Scenespy packaged application and Restoration self-test passed.")
        window.deleteLater()
        application.processEvents()
        raise SystemExit(0)
    ok, message = validate_runtime_dependencies()
    if not ok:
        QMessageBox.critical(None, "Missing Required Dependencies", message)
        raise SystemExit(1)
    if not single_instance():
        QMessageBox.information(None, "Application Already Running", "This application is already running.")
        raise SystemExit(0)
    window = ScenespyApp()
    window.showMaximized()
    raise SystemExit(application.exec())
