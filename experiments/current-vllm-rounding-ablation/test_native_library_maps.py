"""CPU-only tests for runtime driver map recording and its fail-closed guard.

All loader-map records below are synthetic. These tests do not import Torch,
load an extension, query a GPU, or establish runtime qualification evidence.
"""

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


MODULE_DIR = Path(__file__).parent
SPEC = importlib.util.spec_from_file_location(
    "qualification_under_test", MODULE_DIR / "qualification.py")
QUALIFICATION = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(QUALIFICATION)


def driver(path="/usr/lib/libcuda.so.1", *, sha="driver-sha", size=123,
           identity=True):
    return {
        "mapped_path": path,
        "resolved_path": path,
        "pathname_file_sha256": sha,
        "size_bytes": size,
        "pathname_matches_maps_identity": identity,
    }


def manifest(path="/usr/lib/libcuda.so.1", *, sha="driver-sha", size=123):
    return {"runtime_driver_file": {
        "resolved_path": path, "sha256": sha, "size_bytes": size,
    }}


class RuntimeDriverGuardTests(unittest.TestCase):
    def observation(self, *libraries, status="recorded"):
        return {"status": status, "libraries": list(libraries)}

    def test_matching_single_host_driver_passes(self):
        QUALIFICATION.verify_runtime_driver(
            self.observation(driver(), driver("/opt/torch/lib/libcudart.so.12")),
            manifest())

    def test_unavailable_maps_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "Actual native maps"):
            QUALIFICATION.verify_runtime_driver(
                {"status": "unavailable", "reason": "synthetic"}, manifest())

    def test_missing_driver_fails(self):
        with self.assertRaisesRegex(ValueError, "differs"):
            QUALIFICATION.verify_runtime_driver(self.observation(), manifest())

    def test_mapped_stub_fails_even_if_driver_metadata_matches(self):
        with self.assertRaisesRegex(ValueError, "stub"):
            QUALIFICATION.verify_runtime_driver(
                self.observation(driver("/cuda/lib/stubs/libcuda.so.1")),
                manifest("/cuda/lib/stubs/libcuda.so.1"))

    def test_stub_in_any_mapped_library_path_fails(self):
        with self.assertRaisesRegex(ValueError, "stub"):
            QUALIFICATION.verify_runtime_driver(
                self.observation(driver(), {
                    "mapped_path": "/cuda/lib/stubs/libcudart.so.12",
                    "resolved_path": "/cuda/lib/stubs/libcudart.so.12",
                }), manifest())

    def test_wrong_resolved_driver_path_fails(self):
        with self.assertRaisesRegex(ValueError, "differs"):
            QUALIFICATION.verify_runtime_driver(
                self.observation(driver("/other/libcuda.so.1")), manifest())

    def test_wrong_driver_hash_or_size_fails(self):
        for item in (driver(sha="wrong"), driver(size=124)):
            with self.subTest(item=item), self.assertRaisesRegex(ValueError, "differs"):
                QUALIFICATION.verify_runtime_driver(self.observation(item), manifest())

    def test_duplicate_driver_mappings_fail(self):
        with self.assertRaisesRegex(ValueError, "differs"):
            QUALIFICATION.verify_runtime_driver(
                self.observation(driver(), driver()), manifest())

    def test_unverified_maps_inode_or_device_identity_fails(self):
        with self.assertRaisesRegex(ValueError, "differs"):
            QUALIFICATION.verify_runtime_driver(
                self.observation(driver(identity=False)), manifest())


class NativeLibraryMapRecorderTests(unittest.TestCase):
    def test_unreadable_proc_maps_is_explicitly_unavailable(self):
        original = Path.read_text

        def unavailable(path, *args, **kwargs):
            if path == Path("/proc/self/maps"):
                raise PermissionError("synthetic maps denial")
            return original(path, *args, **kwargs)

        with patch.object(Path, "read_text", unavailable):
            observed = QUALIFICATION.native_library_maps()
        self.assertEqual(observed["status"], "unavailable")
        self.assertIn("PermissionError", observed["reason"])

    def test_synthetic_maps_capture_backing_file_identity_and_hash(self):
        with tempfile.TemporaryDirectory(prefix="native-map-fixture-") as temp:
            library = Path(temp) / "libcuda.so.1"
            library.write_bytes(b"synthetic driver bytes")
            stat = library.stat()
            device = f"{os.major(stat.st_dev):x}:{os.minor(stat.st_dev):x}"
            line = (f"7f000000-7f001000 r-xp 00000000 {device} {stat.st_ino} "
                    f"{library}\n")
            original = Path.read_text

            def synthetic_maps(path, *args, **kwargs):
                if path == Path("/proc/self/maps"):
                    return line
                return original(path, *args, **kwargs)

            with patch.object(Path, "read_text", synthetic_maps):
                observed = QUALIFICATION.native_library_maps()

        self.assertEqual(observed["status"], "recorded")
        self.assertEqual(len(observed["libraries"]), 1)
        item = observed["libraries"][0]
        self.assertEqual(item["resolved_path"], str(library.resolve()))
        self.assertTrue(item["pathname_matches_maps_identity"])
        self.assertEqual(item["pathname_file_sha256"], QUALIFICATION.k.sha(b"synthetic driver bytes"))


if __name__ == "__main__":
    unittest.main()
