"""CPU-only tests for exporter phase-receipt-chain validation.

All receipts/logs are synthetic temporary files. These tests do not access
Git, CMake, ELF loaders, CUDA tools, Torch, or a GPU and are not build evidence.
"""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


MODULE_PATH = Path(__file__).with_name("export_build_evidence.py")
SPEC = importlib.util.spec_from_file_location("export_build_evidence", MODULE_PATH)
EXPORTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPORTER)


def sha(data):
    return hashlib.sha256(data).hexdigest()


class PhaseChainFixture:
    def __init__(self, root):
        self.root = Path(root)
        self.source = self.root / "source"
        self.build = self.root / "build"
        self.proof = self.root / "proof"
        for directory in (self.source, self.build, self.proof):
            directory.mkdir()
        self.common = {
            "source": {"revision": EXPORTER.REVISION, "clean": True, "status_porcelain": ""},
            "tool_paths": {"cmake": "/opt/env/bin/cmake", "ninja": "/opt/env/bin/ninja"},
            "tool_versions": {"cmake": {"return_code": 0, "stdout": "cmake test"}},
            "effective_build_environment": {"PATH": "/opt/env/bin:/usr/bin", "CUDA_HOME": "/opt/cuda"},
            "cuda_layout": {"prefix": "/opt/cuda", "layout": "fixture"},
        }
        self.receipts = {}
        commands = {
            "configure": ["/opt/env/bin/cmake", "-S", str(self.source), "-B", str(self.build), "-G", "Ninja"],
            "build": ["/opt/env/bin/cmake", "--build", str(self.build), "--target", EXPORTER.TARGET, "--parallel", "8"],
            "install": ["/opt/env/bin/cmake", "--install", str(self.build), "--component", EXPORTER.TARGET],
        }
        for phase in EXPORTER.PHASES:
            stdout = self.proof / f"{phase}.stdout.log"
            stderr = self.proof / f"{phase}.stderr.log"
            stdout.write_text(f"synthetic {phase} stdout\n")
            stderr.write_text(f"synthetic {phase} stderr\n")
            receipt = {
                "schema": "current-vllm-direct-build-phase-v1", "phase": phase,
                "status": "success", "return_code": 0, "timed_out": False,
                "resource_aborted": None, "interrupted_signal": None,
                "source_path": str(self.source), "build_path": str(self.build),
                "source": dict(self.common["source"]), "command": commands[phase],
                "tool_paths": dict(self.common["tool_paths"]),
                "tool_versions": dict(self.common["tool_versions"]),
                "effective_build_environment": dict(self.common["effective_build_environment"]),
                "cuda_layout": dict(self.common["cuda_layout"]),
                "stdout": {"path": str(stdout), "bytes": stdout.stat().st_size,
                           "sha256": sha(stdout.read_bytes())},
                "stderr": {"path": str(stderr), "bytes": stderr.stat().st_size,
                           "sha256": sha(stderr.read_bytes())},
            }
            if phase != "configure":
                prior_phase = EXPORTER.PHASES[EXPORTER.PHASES.index(phase) - 1]
                prior_path = self.proof / f"{prior_phase}.json"
                prior_bytes = prior_path.read_bytes()
                receipt["prior_receipt"] = {
                    "phase": prior_phase, "path": str(prior_path),
                    "sha256": sha(prior_bytes), "bytes": len(prior_bytes),
                }
            path = self.proof / f"{phase}.json"
            path.write_text(json.dumps(receipt, indent=2) + "\n")
            self.receipts[phase] = receipt


class ExporterPhaseChainTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="exporter-chain-fixture-")
        self.fixture = PhaseChainFixture(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def validate(self):
        return EXPORTER.load_phase_chain(
            self.fixture.proof, self.fixture.source, self.fixture.build)

    def test_complete_synthetic_phase_chain_passes(self):
        chain = self.validate()
        self.assertEqual(tuple(chain), EXPORTER.PHASES)
        self.assertEqual(chain["build"]["receipt"]["prior_receipt"]["phase"], "configure")
        self.assertEqual(chain["install"]["receipt"]["prior_receipt"]["phase"], "build")

    def test_mismatched_tool_identity_is_rejected(self):
        path = self.fixture.proof / "build.json"
        receipt = json.loads(path.read_text())
        receipt["tool_paths"]["cmake"] = "/different/cmake"
        path.write_text(json.dumps(receipt, indent=2) + "\n")
        with self.assertRaisesRegex(ValueError, "tool_paths"):
            self.validate()

    def test_changed_log_bytes_are_rejected(self):
        (self.fixture.proof / "build.stdout.log").write_text("changed after receipt\n")
        with self.assertRaisesRegex(ValueError, "stdout log differs"):
            self.validate()

    def test_wrong_previous_receipt_hash_is_rejected(self):
        path = self.fixture.proof / "build.json"
        receipt = json.loads(path.read_text())
        receipt["prior_receipt"]["sha256"] = "0" * 64
        path.write_text(json.dumps(receipt, indent=2) + "\n")
        with self.assertRaisesRegex(ValueError, "not bound to the preceding phase"):
            self.validate()

    def test_wrong_source_or_build_path_is_rejected(self):
        path = self.fixture.proof / "install.json"
        receipt = json.loads(path.read_text())
        receipt["build_path"] = str(self.fixture.root / "other-build")
        path.write_text(json.dumps(receipt, indent=2) + "\n")
        with self.assertRaisesRegex(ValueError, "build path differs"):
            self.validate()

    def test_configure_command_must_use_recorded_cmake(self):
        command = ["/different/cmake", "-S", str(self.fixture.source),
                   "-B", str(self.fixture.build)]
        with self.assertRaisesRegex(ValueError, "recorded CMake"):
            EXPORTER.validate_configure_invocation(
                command, "/opt/env/bin/cmake", self.fixture.source, self.fixture.build)


class ExporterArtifactMetadataTests(unittest.TestCase):
    def test_load_choice_maps_to_correct_identity(self):
        identities = {"build_tree": {"sha256": "build"}, "installed": {"sha256": "installed"}}
        self.assertIs(EXPORTER.select_artifact_identity(identities, "build"), identities["build_tree"])
        self.assertIs(EXPORTER.select_artifact_identity(identities, "installed"), identities["installed"])
        with self.assertRaisesRegex(ValueError, "Unknown or missing"):
            EXPORTER.select_artifact_identity(identities, "other")

    def _cub_candidates(self, root, include_dirs):
        candidates = []
        for directory in include_dirs:
            header = directory / "cub/version.cuh"
            header.parent.mkdir(parents=True, exist_ok=True)
            header.write_text("#define CUB_VERSION 200900\n")
            candidates.append({"path": str(header.resolve()), "sha256": "fixture", "cub_version_macro": "200900"})
        return candidates

    def test_cub_include_resolution_handles_separate_relative_i_and_isystem(self):
        with tempfile.TemporaryDirectory(prefix="cub-relative-flags-") as raw:
            root = Path(raw)
            build = root / "build"
            database_dir = build / "obj"
            system_include = database_dir / "vendor/include"
            candidates = self._cub_candidates(root, [system_include])
            rows = [{"directory": str(database_dir), "file": "csrc/layernorm_kernels.cu",
                     "arguments_or_command": ["nvcc", "-I", "ordinary/include", "-isystem", "vendor/include"]}]
            result = EXPORTER.resolve_cub_header(candidates, rows, build)
            self.assertEqual(result["status"], "resolved_from_rmsnorm_nvcc_include_order")
            self.assertEqual(result["resolved"][0]["header"]["path"], candidates[0]["path"])

    def test_cub_include_resolution_handles_attached_relative_i_and_isystem(self):
        with tempfile.TemporaryDirectory(prefix="cub-attached-flags-") as raw:
            root = Path(raw)
            build = root / "build"
            database_dir = build / "obj"
            system_include = database_dir / "headers/system"
            candidates = self._cub_candidates(root, [system_include])
            rows = [{"directory": str(database_dir), "file": "csrc/layernorm_kernels.cu",
                     "arguments_or_command": ["nvcc", "-Iordinary/include", "-isystemheaders/system"]}]
            result = EXPORTER.resolve_cub_header(candidates, rows, build)
            self.assertEqual(result["status"], "resolved_from_rmsnorm_nvcc_include_order")
            self.assertEqual(result["resolved"][0]["header"]["path"], candidates[0]["path"])

    def test_ptx_entry_match_is_exact_and_accepts_visible_modifier(self):
        symbol = "_Zfused_add_rms_norm_kernel"
        ptx = """.version 8.0
.target sm_90
.address_size 64
.visible   .entry _Zfused_add_rms_norm_kernel(
    .param .u64 p
)
{
    ret;
}
.entry _Zfused_add_rms_norm_kernel_extra()
{
    ret;
}
// .entry _Zfused_add_rms_norm_kernel_comment()
"""
        matches = EXPORTER.matching_ptx_entries(ptx, [symbol])
        self.assertEqual(matches, [".visible   .entry _Zfused_add_rms_norm_kernel("])
        self.assertEqual(EXPORTER.matching_ptx_entries(ptx, [symbol + "_extra"]),
                         [".entry _Zfused_add_rms_norm_kernel_extra()"])

    def test_ptx_extractor_keeps_only_exact_entry_block_and_headers(self):
        symbol = "_Zfused_add_rms_norm_kernel"
        ptx = """.version 8.0
.target sm_90
.address_size 64
.visible .entry _Zfused_add_rms_norm_kernel(
    .param .u64 p
)
{
    ret;
}
.entry _Zfused_add_rms_norm_kernel_extra()
{
    ret;
}
"""
        with tempfile.TemporaryDirectory(prefix="ptx-extract-") as raw:
            root = Path(raw)
            raw_ptx, output = root / "full.ptx", root / "selected.ptx"
            raw_ptx.write_text(ptx)
            result = EXPORTER.extract_target_ptx_blocks(raw_ptx, [symbol], output)
            text = output.read_text()
            self.assertTrue(result["ptx_available"])
            self.assertEqual(result["matched_symbols"], [symbol])
            self.assertEqual(result["ptx_header_lines"], [".version 8.0", ".target sm_90", ".address_size 64"])
            self.assertIn(".entry " + symbol, text)
            self.assertNotIn(symbol + "_extra", text)
            self.assertEqual(result["target_block_sha256"], sha(output.read_bytes()))

    def test_header_or_comment_text_alone_does_not_claim_ptx(self):
        symbol = "_Zfused_add_rms_norm_kernel"
        self.assertEqual(EXPORTER.matching_ptx_entries(
            ".version 8.0\n// " + symbol + "\n", [symbol]), [])
        with tempfile.TemporaryDirectory(prefix="ptx-no-entry-") as raw:
            root = Path(raw)
            raw_ptx, output = root / "full.ptx", root / "selected.ptx"
            raw_ptx.write_text(".version 8.0\n// " + symbol + "\n")
            result = EXPORTER.extract_target_ptx_blocks(raw_ptx, [symbol], output)
            self.assertFalse(result["ptx_available"])
            self.assertEqual(result["matched_symbols"], [])


if __name__ == "__main__":
    unittest.main()
