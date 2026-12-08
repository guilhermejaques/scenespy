import unittest
from pathlib import Path

from scripts.install_runtime import (CPU_INDEX_URL, CUDA_INDEX_URL,
                                     torch_index_url)


class RuntimeInstallerTests(unittest.TestCase):
    def test_restoration_runtime_is_core_and_has_single_opencv_provider(self):
        root = Path(__file__).parents[1]
        requirements = (root / "requirements-base.txt").read_text(
            encoding="utf-8")
        self.assertIn("numpy==", requirements)
        self.assertIn("opencv-contrib-python==", requirements)
        self.assertNotIn("\nopencv-python==", requirements)
        spec = (root / "Scenespy.spec").read_text(encoding="utf-8")
        self.assertNotIn('"numpy",', spec.split("excludes=[", 1)[1])
        self.assertNotIn('"cv2",', spec.split("excludes=[", 1)[1])

    def test_linux_self_extracting_installer_does_not_default_to_ai(self):
        script = (Path(__file__).parents[1] / "scripts" /
                  "build_linux_installer.sh").read_text(encoding="utf-8")
        self.assertIn('INSTALL_AI="${SCENESPY_INSTALL_AI:-no}"', script)
        self.assertIn('[y/N]', script)

    def test_macos_uses_pypi_for_official_pytorch_wheels(self):
        self.assertIsNone(torch_index_url("cpu", "darwin"))

    def test_linux_and_windows_use_hardware_specific_indexes(self):
        self.assertEqual(torch_index_url("cpu", "linux"), CPU_INDEX_URL)
        self.assertEqual(torch_index_url("cpu", "win32"), CPU_INDEX_URL)
        self.assertEqual(torch_index_url("cuda", "linux"), CUDA_INDEX_URL)
        self.assertEqual(torch_index_url("cuda", "win32"), CUDA_INDEX_URL)


if __name__ == "__main__":
    unittest.main()
