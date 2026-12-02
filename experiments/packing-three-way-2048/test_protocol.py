"""Meaningful CPU-only protocol proofs; not graph/numerical/native evidence."""
import copy
from contextlib import redirect_stderr
import io
import json
import sys
import unittest

import controller
import design
import protocol
import runtime


def tensor(address):
    return {"address": address, "capacity_bytes": protocol.POOL_BYTES[1152]}


def layout():
    timed = [tensor(0x10000000), tensor(0x580000000)]
    return {"timed": {name: copy.deepcopy(timed) for name in protocol.BACKENDS},
            "reference": [tensor(0xB80000000), tensor(0x1080000000)]}


def telemetry():
    samples = [dict(status="valid", monotonic_seconds=t, utilization_percent=80,
                    power_watts=250, memory_used_bytes=80_000_000_000, temperature_c=70)
               for t in (10.0, 11.0, 12.0)]
    return dict(status="recorded", interval_seconds=1, coverage_complete=True,
                sample_count=len(samples), samples=samples)


class ProtocolChecks(unittest.TestCase):
    def test_pilot_seed_is_not_checked_as_a_held_out_timing_seed(self):
        self.assertIsNone(runtime._validated_bursts("pilot", 8600, None, None))
        self.assertEqual(runtime._validated_bursts("timing", 8601, 1, 12), 12)
        with self.assertRaisesRegex(ValueError, "pilot8600"):
            runtime._validated_bursts("pilot", 8601, None, None)
        with self.assertRaisesRegex(ValueError, "timing unit"):
            runtime._validated_bursts("timing", 8600, None, 12)

    def test_exactly_four_full_tensors_make_72_gib(self):
        self.assertEqual(protocol.POOL_BYTES[1152], 18 * (1 << 30))
        self.assertEqual(protocol.validate_output_roles(layout())["persistent_bytes"], 72 * (1 << 30))

    def test_all_timed_implementations_share_both_addresses(self):
        candidate = layout()
        candidate["timed"]["two_physical"][1]["address"] += 256
        with self.assertRaisesRegex(ValueError, "identical ordered output addresses"):
            protocol.validate_output_roles(candidate)

    def test_reference_pair_must_be_disjoint_and_nonaliased(self):
        candidate = layout()
        candidate["reference"][0]["address"] = candidate["timed"]["four_physical"][0]["address"]
        with self.assertRaisesRegex(ValueError, "disjoint"):
            protocol.validate_output_roles(candidate)
        candidate = layout()
        candidate["reference"][1]["address"] = candidate["reference"][0]["address"]
        with self.assertRaisesRegex(ValueError, "alias"):
            protocol.validate_output_roles(candidate)

    def test_capacity_must_cover_the_full_2048_row_output(self):
        candidate = layout()
        candidate["timed"]["qualified_cpp"][0]["capacity_bytes"] = 512 * 4096 * 2
        with self.assertRaisesRegex(ValueError, "capacity"):
            protocol.validate_output_roles(candidate)

    def test_distinct_start_addresses_must_not_have_overlapping_tensor_ranges(self):
        candidate = layout()
        candidate["reference"][0]["address"] = candidate["timed"]["four_physical"][1]["address"] + 1
        with self.assertRaisesRegex(ValueError, "ranges overlap"):
            protocol.validate_output_roles(candidate)

    def test_pilot_derives_one_global_burst_count_from_nine_medians(self):
        conditions = [dict(backend=backend, pool=pool, cuda_seconds=[0.5] * 5,
                           wall_seconds=[1.0] * 5)
                      for backend in protocol.BACKENDS for pool in protocol.POOLS]
        result = protocol.derive_pilot_work(conditions)
        self.assertEqual(result["burst_count"], 60)
        self.assertEqual(result["projected_max_wall_seconds"], 60)
        self.assertEqual(json.loads(json.dumps(result)), result)
        self.assertEqual([(row["backend"], row["pool"]) for row in result["condition_medians"]],
                         [(backend, pool) for backend in protocol.BACKENDS for pool in protocol.POOLS])

    def test_pilot_rejects_missing_or_slow_wall_condition(self):
        conditions = [dict(backend=backend, pool=pool, cuda_seconds=[0.5] * 5,
                           wall_seconds=[1.0] * 5)
                      for backend in protocol.BACKENDS for pool in protocol.POOLS]
        with self.assertRaisesRegex(ValueError, "nine"):
            protocol.derive_pilot_work(conditions[:-1])
        conditions[-1]["wall_seconds"] = [2.0] * 5
        with self.assertRaisesRegex(ValueError, "90 seconds"):
            protocol.derive_pilot_work(conditions)

    def test_each_backend_requires_separate_full_output_tail_and_period_checks(self):
        output_layout = protocol.validate_output_roles(layout())
        proof = {"headroom_bytes": protocol.MINIMUM_FREE_BYTES, "source_hashes_stable": True,
                 "pointers_stable": True, "aliases_valid": True,
                 "period_start": 10.0, "period_end": 12.0, "telemetry": telemetry(),
                 "backend_checks": {name: {"full_rows_compared": 2048,
                                            "comparison_target": "untimed_qualified_cpp_reference",
                                            "mismatches": 0, "tail_preserved": True,
                                            "guard_rows_per_output_checked": 1,
                                            "guard_output_buffers_checked": 4,
                                            "guard_slots_checked": 1152,"guard_mismatches": 0,
                                            "active_prefix_reset": True, "validated_before": True,
                                            "validated_after": True} for name in protocol.BACKENDS},
                 "graph_output_addresses": {"timed": output_layout["timed"],
                                            "reference": output_layout["reference"]}}
        self.assertTrue(protocol.validate_period_proof(proof, layout()))
        damaged = copy.deepcopy(proof)
        damaged["backend_checks"]["two_physical"]["mismatches"] = 1
        with self.assertRaisesRegex(ValueError, "two_physical"):
            protocol.validate_period_proof(damaged, layout())
        damaged = copy.deepcopy(proof)
        damaged["backend_checks"]["two_physical"]["guard_slots_checked"] = 64
        with self.assertRaisesRegex(ValueError, "two_physical"):
            protocol.validate_period_proof(damaged, layout())
        damaged = copy.deepcopy(proof)
        damaged["backend_checks"]["two_physical"]["guard_output_buffers_checked"] = 2
        with self.assertRaisesRegex(ValueError, "two_physical"):
            protocol.validate_period_proof(damaged, layout())

    def test_original_full_memory_sampler_coverage_stays_separate(self):
        self.assertTrue(protocol.telemetry_complete(telemetry(), 10.0, 12.0))
        bad = telemetry()
        bad["samples"][1]["status"] = "partial"
        self.assertFalse(protocol.telemetry_complete(bad, 10.0, 12.0))

    def test_rate_summary_uses_frozen_six_period_order_and_two_rates_per_backend(self):
        plan = design.load()
        records = []
        for seed in range(8601, 8607):
            for pool in protocol.POOLS:
                order = plan["timing"]["orders"][str(seed)]["backends_by_pool"][str(pool)]
                for period, backend in enumerate(order):
                    records.append(dict(seed=seed, pool=pool, backend=backend, period_index=period,
                                        work_count=10,
                                        wall_seconds={"four_physical": 1, "two_physical": 2,
                                                      "qualified_cpp": 4}[backend],
                                        cuda_seconds={"four_physical": 1, "two_physical": 2,
                                                      "qualified_cpp": 4}[backend]))
        result = protocol.summarize_rates(records)
        self.assertEqual(result[1][8601]["ratios"]["two_physical"], {"wall": 2, "cuda": 2})
        self.assertEqual(result[1][8601]["two_vs_cpp_ratio"], {"wall": 2, "cuda": 2})
        self.assertEqual(result[1][8601]["ratios"]["qualified_cpp"], {"wall": 4, "cuda": 4})
        self.assertEqual(result[1][8601]["ratios"]["two_physical"]["wall"]
                         * result[1][8601]["two_vs_cpp_ratio"]["wall"],
                         result[1][8601]["ratios"]["qualified_cpp"]["wall"])
        corrupted_work = copy.deepcopy(records)
        corrupted_work[0]["work_count"] += 1
        with self.assertRaisesRegex(ValueError, "single pilot-frozen count"):
            protocol.summarize_rates(corrupted_work)
        records[0]["backend"] = "two_physical" if records[0]["backend"] != "two_physical" else "four_physical"
        with self.assertRaisesRegex(ValueError, "order"):
            protocol.summarize_rates(records)

    def test_component_disagreement_and_full_memory_composite_are_separate(self):
        pool_result = {seed: {"ratios": {
            "two_physical": {"wall": 1.06, "cuda": 1.06},
            "qualified_cpp": {"wall": 1.04, "cuda": 1.04}}
        } for seed in range(8601, 8607)}
        full_memory = {seed: {"exact": True, "headroom": True, "full_memory_coverage": True}
                       for seed in range(8601, 8607)}
        self.assertEqual(protocol.pool_decisions(pool_result, full_memory), {
            "four_vs_two_performance_component": True,
            "four_vs_cpp_performance_component": False,
            "component_disagreement": True,
            "full_memory_coverage_complete": True,
            "four_vs_two_full_memory_composite_eligible": True,
            "four_vs_cpp_full_memory_composite_eligible": False})
        full_memory[8601]["full_memory_coverage"] = False
        decision = protocol.pool_decisions(pool_result, full_memory)
        self.assertFalse(decision["full_memory_coverage_complete"])
        self.assertFalse(decision["four_vs_two_full_memory_composite_eligible"])

    def test_component_decision_rejects_nonfinite_or_missing_ratios(self):
        ratios = {seed: {"wall": 1.06, "cuda": 1.06} for seed in range(8601, 8607)}
        damaged = copy.deepcopy(ratios)
        damaged[8601]["cuda"] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite positive"):
            protocol.component_decision(damaged, "two_physical")
        damaged = copy.deepcopy(ratios)
        del damaged[8601]["wall"]
        with self.assertRaisesRegex(ValueError, "wall and CUDA"):
            protocol.component_decision(damaged, "two_physical")

    def test_structural_source_design_has_explicit_registration_state(self):
        plan = design.load()
        self.assertIs(protocol.validate_plan(plan), plan)
        self.assertIs(type(plan["registered"]), bool)
        self.assertEqual(set(plan["backends"]), set(protocol.BACKENDS))

    def test_execution_entry_fails_closed_without_importing_gpu_modules(self):
        plan = copy.deepcopy(design.load())
        plan["registered"] = False
        plan["phase"] = "prospective_design_only"
        plan.pop("registration", None)
        with self.assertRaisesRegex(RuntimeError, "registered prospective prototype"):
            protocol.require_execution_blocked(plan)
        self.assertFalse(any(name in sys.modules for name in ("torch", "triton", "cupy")))

    def test_controller_entry_prints_blocked_receipt_before_any_runtime(self):
        output = io.StringIO()
        with redirect_stderr(output):
            status = controller.main(["_worker", "--mode", "pilot", "--seed", "8600",
                                      "--output", "/tmp/not-created.json", "--extension", "/tmp/not-created.so"])
        self.assertEqual(status, 1)
        self.assertIn('"status": "refused"', output.getvalue())

    def test_activation_attempt_is_rejected_even_if_a_copy_flips_registration(self):
        plan = copy.deepcopy(design.load())
        plan["registered"] = False
        plan["phase"] = "prospective_design_only"
        plan.pop("registration", None)
        plan["registered"] = True
        plan["phase"] = "registered_runtime"
        with self.assertRaisesRegex(ValueError, "reviewed evidence"):
            protocol.require_execution_blocked(plan)


if __name__ == "__main__":
    unittest.main()
