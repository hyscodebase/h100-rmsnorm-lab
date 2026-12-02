"""CPU-only adapter, common-capture and per-period corruption checks."""
import hashlib
from types import SimpleNamespace
import sys
import unittest

import adapters
import runtime_skeleton
import protocol


class FakeTensor:
    def __init__(self, address, nbytes=protocol.POOL_BYTES[1152]):
        self.address = address
        self.nbytes = nbytes

    def data_ptr(self):
        return self.address

    def numel(self):
        return self.nbytes

    def element_size(self):
        return 1


class FakeCompiled:
    def __init__(self, code, warps=4, regs=56, spills=0):
        self.metadata = SimpleNamespace(num_warps=warps)
        self.n_regs = regs
        self.n_spills = spills
        self.asm = {"cubin": code}


def snapshots():
    return {name: {"reference_role": "untimed_qualified_cpp", "full_rows_compared": 2048,
                   "normalized_mismatches": 0, "residual_mismatches": 0,
                   "tail_rows_compared": 1536, "tail_mismatches": 0,
                   "active_prefix_reset_verified": True}
            for name in protocol.BACKENDS}


class AdapterChecks(unittest.TestCase):
    def test_cpp_wrapper_requires_in_place_none_return(self):
        calls = []
        adapter = adapters.bind_cpp(lambda x, r, w, eps: calls.append((x, r, w, eps)))
        self.assertIsNone(adapter.invoke("x", "r", "w"))
        self.assertEqual(calls, [("x", "r", "w", 1e-6)])

    def test_cpp_wrapper_rejects_non_none_return(self):
        adapter = adapters.bind_cpp(lambda *args: object())
        with self.assertRaisesRegex(RuntimeError, "must return None"):
            adapter.invoke("x", "r", "w")

    def test_all_roles_are_explicit_and_codegen_expectations_are_distinct(self):
        bound = adapters.bind_all(lambda *args: None, lambda *args: None, lambda *args: None)
        self.assertEqual(set(bound), set(protocol.BACKENDS))
        self.assertIsNone(bound["qualified_cpp"].expected_codegen)
        self.assertEqual(bound["four_physical"].expected_codegen["num_warps"], 4)
        self.assertEqual(bound["two_physical"].expected_codegen["num_warps"], 2)
        self.assertNotEqual(bound["four_physical"].expected_codegen,
                            bound["two_physical"].expected_codegen)

    def test_triton_adapter_accepts_injected_compiled_result_with_expected_identity(self):
        code = b"CPU fixture cubin bytes"
        expected = dict(adapters.EXPECTED_CODEGEN["four_physical"],
                        cubin_sha256=hashlib.sha256(code).hexdigest())
        compiled = FakeCompiled(code)
        adapter = adapters.bind_triton("four_physical", lambda *args: compiled,
                                       _test_expected_codegen=expected)
        self.assertIs(adapter.invoke("x", "r", "w"), compiled)

    def test_triton_adapter_rejects_none_and_codegen_corruption(self):
        expected = dict(adapters.EXPECTED_CODEGEN["four_physical"])
        with self.assertRaisesRegex(RuntimeError, "did not return compiled"):
            adapters.bind_triton("four_physical", lambda *args: None).invoke("x", "r", "w")
        code = b"CPU fixture cubin bytes"
        expected["cubin_sha256"] = hashlib.sha256(code).hexdigest()
        corrupt = FakeCompiled(code, warps=2)
        adapter = adapters.bind_triton("four_physical", lambda *args: corrupt,
                                       _test_expected_codegen=expected)
        with self.assertRaisesRegex(RuntimeError, "identity/resources"):
            adapter.invoke("x", "r", "w")

    def test_triton_cubin_text_is_hashed_as_compiled_bytes(self):
        cubin_text = "CPU fixture cubin text"
        expected = dict(adapters.EXPECTED_CODEGEN["two_physical"],
                        cubin_sha256=hashlib.sha256(cubin_text.encode()).hexdigest())
        compiled = FakeCompiled(cubin_text, warps=2, regs=96)
        adapter = adapters.bind_triton("two_physical", lambda *args: compiled,
                                       _test_expected_codegen=expected)
        self.assertIs(adapter.invoke("x", "r", "w"), compiled)

    def test_common_output_pair_is_identical_ordered_and_reference_disjoint(self):
        common = (FakeTensor(0x10000000), FakeTensor(0x580000000))
        reference = (FakeTensor(0xB80000000), FakeTensor(0x1080000000))
        bound = {name: common for name in protocol.BACKENDS}
        self.assertTrue(adapters.validate_capture_bindings(bound, common, reference))
        reordered = {name: common[::-1] for name in protocol.BACKENDS}
        with self.assertRaisesRegex(ValueError, "identical ordered"):
            adapters.validate_capture_bindings(reordered, common, reference)

    def test_capture_rejects_new_wrapper_and_partial_reference_overlap(self):
        common = (FakeTensor(0x10000000), FakeTensor(0x580000000))
        reference = (FakeTensor(0xB80000000), FakeTensor(0x1080000000))
        copied = (FakeTensor(common[0].address), common[1])
        role_map = {name: common for name in protocol.BACKENDS}
        role_map["two_physical"] = copied
        with self.assertRaisesRegex(ValueError, "identical ordered"):
            adapters.validate_capture_bindings(role_map, common, reference)
        overlap = (FakeTensor(common[1].address + 1), FakeTensor(0x1080000000))
        with self.assertRaisesRegex(ValueError, "ranges overlap"):
            adapters.validate_capture_bindings({name: common for name in protocol.BACKENDS}, common, overlap)

    def test_per_backend_full_row_tail_and_source_pointer_snapshots_pass(self):
        self.assertTrue(adapters.validate_period_snapshots(
            snapshots(), snapshots(), {"src": "a"}, {"src": "a"}, {"out": 10}, {"out": 10}))

    def test_period_snapshot_corruption_identifies_backend_and_phase(self):
        after = snapshots()
        after["four_physical"]["tail_mismatches"] = 1
        with self.assertRaisesRegex(ValueError, "four_physical after"):
            adapters.validate_period_snapshots(snapshots(), after, {"src": "a"}, {"src": "a"},
                                               {"out": 10}, {"out": 10})
        with self.assertRaisesRegex(ValueError, "source hashes or tensor pointers"):
            adapters.validate_period_snapshots(snapshots(), snapshots(), {"src": "a"}, {"src": "b"},
                                               {"out": 10}, {"out": 10})

    def test_runtime_skeleton_blocks_before_touching_injected_integrations(self):
        class Untouchable:
            def __getattribute__(self, name):
                raise AssertionError("integration touched before registration")

        before = set(sys.modules)
        with self.assertRaisesRegex(RuntimeError, "Unregistered"):
            runtime_skeleton.run({"registered": False}, Untouchable(), Untouchable())
        with self.assertRaisesRegex(RuntimeError, "No reviewed"):
            runtime_skeleton.run({"registered": True}, Untouchable(), Untouchable())
        self.assertEqual(before & {"torch", "triton"}, set(sys.modules) & {"torch", "triton"})


if __name__ == "__main__":
    unittest.main()
