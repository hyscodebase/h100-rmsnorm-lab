"""CPU-only synthetic transport/queue tests. No SSH, GPU or scientific exports.

The protocol's scientific record validator is explicitly mocked here: these
fixtures test coordinator transport and identity rules, not GPU integration.
"""
import ast
import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest import mock

import campaign as c
import energy_counter as e


def synthetic_energy_period(period, ordinal):
    """Fabricate clock/counter metadata in memory; never query NVML or a GPU."""
    begin = 1_000_000_000 + ordinal * 100_000_000_000
    end = begin + int(period["wall_seconds"] * 1_000_000_000)
    offset = 1_800_000_000_000_000_000
    def endpoint(sample, start, finish, energy):
        def sandwich(before):
            return dict(monotonic_before_ns=before, realtime_ns=offset + before + 50,
                        monotonic_after_ns=before + 100)
        return dict(field_id=83, api_status=0, field_status=0, value_type=3,
                    energy_mj=energy, timestamp_us=(offset + sample) // 1000,
                    latency_usec=0, status="valid", api_call_start_ns=start, api_call_end_ns=finish,
                    clock_before=sandwich(start - 200), clock_after=sandwich(finish + 100))
    opening = endpoint(begin - 5_000_000, begin - 4_000_000, begin - 3_000_000, 1_000_000)
    closing = endpoint(end + 5_000_000, end + 6_000_000, end + 7_000_000, 2_000_000)
    rows = period["norm_calls"] * 2048
    energy = e.validate_pair(opening, closing, begin, end, expected_rows=rows)
    if energy["status"] != "valid":
        raise AssertionError("Invalid CPU-only endpoint fixture: " + repr(energy))
    snapshot = dict(processes=dict(status="recorded", available=True, rows=[dict(pid=12345)]))
    admission = e.resource_process_admissible(snapshot, own_pid=12345)
    period.update(normalized_rows=rows, work_start_ns=begin, work_end_ns=end, observer_pid=12345,
                  work_clock="time.perf_counter_ns", work_performed=True,
                  energy_opening=opening, energy_closing=closing, energy=energy,
                  energy_admission=dict(status="valid"), resource_before=copy.deepcopy(snapshot),
                  resource_after=copy.deepcopy(snapshot), resource_admission_before=copy.deepcopy(admission),
                  resource_admission_after=copy.deepcopy(admission))
    return period


def fixture(temporary, stage="timing"):
    root = Path(temporary).resolve()
    plan = copy.deepcopy(c.k.load_plan())
    plan["registered"] = True  # Fabricated CPU fixture; require_registered is mocked.
    plan.update(maximum_unit_seconds=900, cleanup_grace_seconds=30)
    local = {name: str(root / (name + ".json")) for name in (*c.EVIDENCE_NAMES, "source_identity")}
    local.update(timing_pin=None, pilot_record=None, state_dir=str(root / "state"), results_dir=str(root / "results"))
    remote = dict(lab=c.LAB, primary_prefix=c.PRIMARY, cuda_prefix=str(c.DATA / "cuda129-official-payload"),
                  upstream_source=c.UPSTREAM_LOCAL_DISK, extension=str(c.DATA / "proof/_C_stable_libtorch.abi3.so"),
                  **{name: str(c.DATA / "CPU-only-evidence" / (name + ".json")) for name in c.EVIDENCE_NAMES},
                  timing_pin=None, output_dir=str(c.DATA / "qualification/CPU-ONLY-NOT-EXECUTED"))
    config = dict(schema_version=1, reviewed=True, host=c.HOST,
                  review_url="https://github.com/hyscodebase/h100-rmsnorm-lab/issues/999999",
                  local=local, remote=remote, runtime_environment=c.expected_environment(remote))
    path = root / "config.json"
    path.write_bytes(c.k.canonical(config))
    binding = dict(schema_version=1, stage=stage, binding_sha256="a" * 64, plan_sha256="b" * 64,
                   controller={}, dependency_controller={}, source_files={},
                   input_sha256={name: "c" * 64 for name in (*c.EVIDENCE_NAMES, "source_identity", "timing_pin")},
                   public_proof={"CPU_ONLY_SYNTHETIC": True},
                   timing=None if stage == "pilot" else dict(replay_bursts_per_period=20, sha256="d" * 64))
    if stage == "timing":
        # Runner-only fixture; missing-pin tests retain the actual missing config.
        remote["timing_pin"] = str(c.DATA / "CPU-only-evidence/timing.json")
    return plan, config, binding, {}, path


def archive(files):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return stream.getvalue()


def unit_files(plan, config, binding, job, code=0):
    mode, pool, seed = job
    request = c.request_for(plan, config, binding, *job)
    transport = dict(schema_version=1, mode=mode, pool=pool, seed=seed, timed_out=False,
                     binding_sha256=binding["binding_sha256"], input_files=request["input_files"],
                     controller=binding["controller"], remote_record_path=request["unit_dir"] + "/record.json",
                     public_supervisor_environment=config["runtime_environment"], cli_returncode=code)
    record = dict(study_id=plan["study_id"], mode=mode, pool=pool, seed=seed,
                  status="energy_inconclusive" if code == 3 else "numerical_rejection" if code == 2 else "qualified" if mode == "pilot" else "measured",
                  gate_passed=code == 0, supervisor_closed=True, supervisor_returncode=code,
                  plan_sha256=binding["plan_sha256"], public_proof=binding["public_proof"],
                  started_utc="2026-01-01T00:00:00+00:00", finished_utc="2026-01-01T00:00:01+00:00",
                  supervisor_closed_utc="2026-01-01T00:00:02+00:00", compiled_artifacts={},
                  CPU_ONLY_SYNTHETIC=True, performance_collection=mode == "timing",
                  validation={name: True for name in ("reference_outputs_bit_exact", "active_pool_outputs_bit_exact",
                                                       "source_hashes_stable", "source_pointers_stable", "graph_topology_valid")},
                  telemetry=dict(status="endpoint_and_boundary_snapshots"),
                  energy_admitted=code == 0 and mode == "timing", periods=[])
    if code == 3:
        record["inconclusive_reason"] = "CPU-only fabricated counter failure"
        record["energy_valid"] = False
        record["energy_admitted"] = False
        record["periods"] = [dict(index=0, energy_admission=dict(status="inconclusive"),
                                  CPU_ONLY_INELIGIBLE_PARTIAL=True)] if mode == "timing" else []
    elif code == 2:
        record["rejection_stage"] = "CPU-only fabricated exactness rejection"
    elif mode == "pilot":
        record["pilot_conditions"] = [dict(backend=backend, pool=size,
                                           samples=[dict(replay_count=8, wall_seconds=0.01, cuda_event_seconds=0.009) for _ in range(5)])
                                       for backend in ("A", "B") for size in plan["tensor"]["pool_sizes"]]
        probe = synthetic_energy_period(dict(norm_calls=1, wall_seconds=0.1), 0)
        record["energy_counter_probe"] = probe["energy_opening"]
        record["counter_support_qualification"] = dict(status="valid", opening=probe["energy_opening"],
            closing=probe["energy_closing"], closing_status=e.reading_status(probe["energy_closing"]),
            replay_bursts=8,graph_replays=64,reset_calls=8*8*1152,norm_calls=8*8*1152,
            normalized_rows=8*8*1152*2048,pre_validation=copy.deepcopy(record["validation"]),
            post_validation=copy.deepcopy(record["validation"]))
        record["calibration"] = c.k.derive_pilot_work(record["pilot_conditions"])
    else:
        bursts = binding["timing"]["replay_bursts_per_period"]
        order = plan["timing"]["order_balance"][str(seed)]["backend_order"]
        record["periods"] = [dict(index=index, backend=backend, replay_bursts=bursts, graph_replays=bursts * 8,
                                   reset_calls=bursts * 8 * 1152, norm_calls=bursts * 8 * 1152,
                                   wall_seconds=30.0, cuda_event_seconds=29.0,
                                   validation=dict(active_pool_outputs_bit_exact=True)) for index, backend in enumerate(order)]
        for index, period in enumerate(record["periods"]):
            synthetic_energy_period(period, index)
    binary = b"CPU-ONLY-NOT-A-CUDA-BINARY"
    record["compiled_artifacts"]["fixture.cubin"] = dict(path=request["unit_dir"] + "/record-artifacts/fixture.cubin", sha256=c.k.sha(binary))
    return {"transport.json": c.k.canonical(transport), "record.json": c.k.canonical(record),
            "cli.stdout": b"CPU-only fabricated public stdout\n", "cli.stderr": b"",
            "record-artifacts/fixture.cubin": binary}


def synthetic_scientific_validator(plan, record, **kwargs):
    if record.get("CPU_ONLY_SYNTHETIC") is not True:
        raise ValueError("This mock admits only explicitly fabricated CPU transport fixtures")


class CoordinatorCPU(unittest.TestCase):
    def test_false_guard_precedes_config_state_and_runner(self):
        plan = copy.deepcopy(c.k.load_plan())
        plan["registered"] = False
        prepare, runner = mock.Mock(), mock.Mock()
        for stage in ("pilot", "timing"):
            with self.subTest(stage=stage), self.assertRaisesRegex(ValueError, "registered=false"):
                c.run_campaign(plan, Path("missing"), stage, prepare=prepare, runner=runner)
        prepare.assert_not_called()
        runner.assert_not_called()

    def test_actual_dryrun_has_no_subprocess_and_balanced_six_jobs(self):
        with mock.patch.object(c.subprocess, "run", side_effect=AssertionError("No subprocess")), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(c.main(["--dry-run"]), 0)
        result = json.loads(out.getvalue())
        self.assertEqual(result["registered"], c.k.load_plan()["registered"])
        self.assertEqual(len(result["pilot_jobs"]), 1)
        self.assertEqual(len(result["heldout_jobs"]), 6)
        plan = c.k.load_plan()
        self.assertEqual(plan["study_id"], "current-four-energy-p1-20261201")
        self.assertEqual(plan["pilot"]["seed"], 7300)
        self.assertEqual(plan["timing"]["heldout_seeds"], list(range(7301, 7307)))
        self.assertTrue(all(x["pool_order"] == [1] for x in plan["timing"]["order_balance"].values()))
        self.assertEqual(sorted(x["backend_order"] for x in plan["timing"]["order_balance"].values()), ["ABBA"] * 3 + ["BAAB"] * 3)

    def test_missing_timing_pin_refused_before_git_and_state(self):
        with tempfile.TemporaryDirectory(prefix="pipeline-missing-pin-CPU-") as temporary:
            plan, config, binding, evidence, path = fixture(temporary)
            with mock.patch.object(c.k, "require_registered"), \
                 mock.patch.object(c.k, "verify_positive_prerequisite", return_value={"CPU_ONLY_SYNTHETIC": True}), \
                 mock.patch.object(c, "git") as git:
                with self.assertRaisesRegex(ValueError, "TIMING_PIN"):
                    c.prepare_binding(plan, path, "timing", root=Path(temporary))
                git.assert_not_called()
            self.assertFalse(Path(config["local"]["state_dir"]).exists())

    def test_cpu_binding_preserves_pin_bytes_without_minting_runtime_capability(self):
        """Mock reviewed Git/closure identity only; actual coordinator byte binding."""
        with tempfile.TemporaryDirectory(prefix="pipeline-input-binding-CPU-") as temporary:
            root = Path(temporary).resolve()
            plan, config, _, _, path = fixture(root, "pilot")
            old_plan_name = "experiments/current-four-physical-qualification/plan.json"
            old_plan = dict(registration=dict(prior_native_summary_sha256="1" * 64, prior_current_summary_sha256="2" * 64,
                                               prior_ablation_summary_sha256="6" * 64,
                                               prior_ablation_matched_audit_sha256="7" * 64))
            target = root / old_plan_name
            target.parent.mkdir(parents=True)
            target.write_bytes(c.k.canonical(old_plan))
            source = {}
            for category in ("candidate", "fixture_origins"):
                name = "CPU-" + category + ".py"
                (root / name).write_bytes(b"CPU-only source fixture")
                source[category] = dict(sources={name: dict(sha256=c.k.sha((root / name).read_bytes()))})
            ablation_pin = dict(qualification_revision="3" * 40, source_identity_sha256=c.k.sha(c.k.canonical(source)),
                                extension_sha256=plan["operator"]["extension_sha256"],
                                controller={old_plan_name: c.k.sha(target.read_bytes())})
            manifest = dict(source_identity_sha256=ablation_pin["source_identity_sha256"],
                            extension=dict(path=config["remote"]["extension"], sha256=ablation_pin["extension_sha256"]))
            matched = dict(all_matched=True, CPU_ONLY_SYNTHETIC=True)
            summary = dict(matched_predecessor=matched, CPU_ONLY_SYNTHETIC=True)
            payloads = dict(source_pin=ablation_pin, pipeline_pin={"CPU_ONLY_SYNTHETIC": True},
                            build_manifest=manifest, ablation_summary=summary, matched_audit=matched, source_identity=source)
            for name, value in payloads.items():
                Path(config["local"][name]).write_bytes(c.k.canonical(value))
            reg = plan["registration"]
            reg.update(prior_ablation_source_pin_sha256=c.k.sha(c.k.canonical(ablation_pin)),
                       prior_ablation_manifest_sha256=c.k.sha(c.k.canonical(manifest)),
                       prior_ablation_summary_sha256=c.k.sha(c.k.canonical(summary)),
                       matched_predecessor_sha256=c.k.sha(c.k.canonical(matched)),
                       prior_ablation_qualification_revision=ablation_pin["qualification_revision"],
                       prior_ablation_controller_sha256=c.k.sha(c.k.canonical(ablation_pin["controller"])),
                       prior_ablation_publication_revision="4" * 40, prior_ablation_summary_path="results/CPU-summary.json",
                       prior_pipeline_summary_sha256="8" * 64)
            own_identity = dict(qualification_revision="5" * 40, controller={}, plan_sha256=c.k.sha(c.k.canonical(plan)))
            def fake_git(_root, *args):
                if args == ("config", "--get", "rmsnorm.host"):
                    return b"traithon-h100\n"
                if args == ("cat-file", "blob", "4" * 40 + ":results/CPU-summary.json"):
                    return c.k.canonical(summary)
                raise AssertionError("Unexpected CPU fixture Git call")
            with mock.patch.object(c.k, "require_registered"), \
                 mock.patch.object(c.k, "verify_positive_prerequisite", return_value={"CPU_ONLY_SYNTHETIC": True}) as prerequisite, \
                 mock.patch.object(c.k, "pipeline_pin_identity", return_value=own_identity), \
                 mock.patch.object(c.k, "validate_positive_ablation_summary"), \
                 mock.patch.object(c.k, "prepare", side_effect=AssertionError("Mac cannot mint a runtime capability")), \
                 mock.patch.object(c, "git", side_effect=fake_git):
                _, bound, _ = c.prepare_binding(plan, path, "pilot", root=root)
                prerequisite.assert_called_once_with(plan, root=root)
                self.assertIs(bound["public_proof"]["timing_pin_sha256"], None)
                self.assertEqual(bound["input_sha256"]["source_pin"], reg["prior_ablation_source_pin_sha256"])
                Path(config["local"]["source_pin"]).write_bytes(b"CPU-only tamper")
                with self.assertRaises((ValueError, json.JSONDecodeError)):
                    c.prepare_binding(plan, path, "pilot", root=root)
            self.assertFalse(Path(config["local"]["state_dir"]).exists())

    def test_missing_positive_four_warp_evidence_refuses_before_config_state_or_runner(self):
        plan = copy.deepcopy(c.k.load_plan())
        plan["registered"] = True  # Isolated CPU guard fixture, never activation.
        never = mock.Mock(side_effect=AssertionError("No SSH before positive prerequisite"))
        with mock.patch.object(c.k, "require_registered"), \
             mock.patch.object(c.k, "verify_positive_prerequisite", side_effect=ValueError("Synthetic missing positive four-warp evidence")), \
             mock.patch.object(c, "load_config", side_effect=AssertionError("Config must remain unread")) as config, \
             mock.patch.object(c, "local_lock", side_effect=AssertionError("State must remain untouched")) as state:
            with self.assertRaisesRegex(ValueError, "positive four-warp evidence"):
                c.run_campaign(plan, Path("missing-config"), "pilot", runner=never)
        config.assert_not_called()
        state.assert_not_called()
        never.assert_not_called()

    def test_all_six_synthetic_units_and_same_binding_resume(self):
        with tempfile.TemporaryDirectory(prefix="pipeline-queue-CPU-") as temporary:
            plan, config, binding, evidence, path = fixture(temporary)
            seen = []
            def runner(request, _config, **kwargs):
                job = request["mode"], request["pool"], request["seed"]
                seen.append(job)
                return dict(returncode=0, timed_out=False, stderr=b"", stdout=archive(unit_files(plan, config, binding, job)))
            prepare = lambda *_: (config, binding, evidence)
            with mock.patch.object(c.k, "require_registered"), mock.patch.object(c.k, "validate_completed_record", side_effect=synthetic_scientific_validator, create=True):
                result, code = c.run_campaign(plan, path, prepare=prepare, runner=runner)
                self.assertEqual((result["completed_units"], code), (6, 0))
                never = mock.Mock(side_effect=AssertionError("No duplicate launch"))
                c.run_campaign(plan, path, prepare=prepare, runner=never)
                never.assert_not_called()
                changed = dict(binding, input_sha256={**binding["input_sha256"], "pipeline_pin": "9" * 64})
                with self.assertRaisesRegex(ValueError, "Resume refused"):
                    c.run_campaign(plan, path, prepare=lambda *_: (config, changed, evidence), runner=never)
            self.assertEqual(seen, c.jobs(plan))

    def test_pilot_is_one_unit_and_numerical_failure_stops_resume(self):
        with tempfile.TemporaryDirectory(prefix="pipeline-negative-CPU-") as temporary:
            plan, config, binding, evidence, path = fixture(temporary, "pilot")
            seen = []
            def runner(request, _config, **kwargs):
                job = request["mode"], request["pool"], request["seed"]
                seen.append(job)
                return dict(returncode=0, timed_out=False, stderr=b"", stdout=archive(unit_files(plan, config, binding, job, 2)))
            with mock.patch.object(c.k, "require_registered"), mock.patch.object(c.k, "validate_completed_record", side_effect=synthetic_scientific_validator, create=True):
                prepare = lambda *_: (config, binding, evidence)
                result, code = c.run_campaign(plan, path, "pilot", prepare=prepare, runner=runner)
                self.assertEqual((result["state"], code, len(seen)), ("numerical_rejection", 2, 1))
                c.run_campaign(plan, path, "pilot", prepare=prepare, runner=runner)
            self.assertEqual(len(seen), 1)

    def test_heldout_numerical_failure_stops_following_units(self):
        with tempfile.TemporaryDirectory(prefix="pipeline-timing-negative-CPU-") as temporary:
            plan, config, binding, evidence, path = fixture(temporary)
            seen = []
            def runner(request, _config, **kwargs):
                job = request["mode"], request["pool"], request["seed"]
                seen.append(job)
                return dict(returncode=0, timed_out=False, stderr=b"", stdout=archive(unit_files(plan, config, binding, job, 2)))
            with mock.patch.object(c.k, "require_registered"), mock.patch.object(c.k, "validate_completed_record", side_effect=synthetic_scientific_validator, create=True):
                result, code = c.run_campaign(plan, path, prepare=lambda *_: (config, binding, evidence), runner=runner)
            self.assertEqual((result["state"], code, len(seen)), ("numerical_rejection", 2, 1))

    def test_energy_inconclusive_retains_artifacts_stops_queue_and_never_retries(self):
        for stage in ("pilot", "timing"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory(prefix="energy-inconclusive-CPU-") as temporary:
                plan, config, binding, evidence, path = fixture(temporary, stage)
                seen = []
                def runner(request, _config, **kwargs):
                    job = request["mode"], request["pool"], request["seed"]
                    seen.append(job)
                    return dict(returncode=0, timed_out=False, stderr=b"",
                                stdout=archive(unit_files(plan, config, binding, job, 3)))
                prepare = lambda *_: (config, binding, evidence)
                with mock.patch.object(c.k, "require_registered"), \
                        mock.patch.object(c.k, "validate_completed_record", side_effect=synthetic_scientific_validator):
                    result, code = c.run_campaign(plan, path, stage, prepare=prepare, runner=runner)
                    self.assertEqual((result["state"], code, len(seen)), ("energy_inconclusive", 3, 1))
                    state, canonical = c.stage_paths(config, stage)
                    record = json.loads((canonical / (c.key(*seen[0]) + ".json")).read_bytes())
                    self.assertEqual(record["inconclusive_reason"], "CPU-only fabricated counter failure")
                    if stage == "timing":
                        self.assertEqual(record["periods"][0]["CPU_ONLY_INELIGIBLE_PARTIAL"], True)
                    self.assertEqual(len(record["compiled_artifacts"]), 1)
                    self.assertEqual(len(list(state.glob("attempts/*/downloaded/record-artifacts/*.cubin"))), 1)
                    never = mock.Mock(side_effect=AssertionError("Inconclusive units cannot be retried"))
                    again, code = c.run_campaign(plan, path, stage, prepare=prepare, runner=never)
                    self.assertEqual((again["state"], code), ("energy_inconclusive", 3))
                    never.assert_not_called()
                self.assertEqual(c.local_status(plan, config)["stages"][stage]["state"], "energy_inconclusive")

    def test_pause_after_atomic_unit_and_ambiguous_state_refusal(self):
        with tempfile.TemporaryDirectory(prefix="pipeline-pause-CPU-") as temporary:
            plan, config, binding, evidence, path = fixture(temporary)
            seen = []
            def runner(request, _config, **kwargs):
                job = request["mode"], request["pool"], request["seed"]
                seen.append(job)
                c.write_json(Path(config["local"]["state_dir"]) / "PAUSED", {"CPU_ONLY": True})
                return dict(returncode=0, timed_out=False, stderr=b"", stdout=archive(unit_files(plan, config, binding, job)))
            with mock.patch.object(c.k, "require_registered"), mock.patch.object(c.k, "validate_completed_record", side_effect=synthetic_scientific_validator, create=True):
                result, code = c.run_campaign(plan, path, prepare=lambda *_: (config, binding, evidence), runner=runner)
            self.assertEqual((result["state"], result["completed_units"], len(seen)), ("paused", 1, 1))
            state, _ = c.stage_paths(config, "timing")
            (state / "attempts" / "incomplete").mkdir()
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                c.resume_records(plan, config, binding, evidence, "timing")

    def test_interrupted_transport_preserves_partial_bytes_and_refuses_retry(self):
        with tempfile.TemporaryDirectory(prefix="pipeline-partial-CPU-") as temporary:
            plan, config, binding, evidence, path = fixture(temporary)
            def interrupted(request, _config, *, capture_dir):
                (capture_dir / "ssh.stdout.partial").write_bytes(b"opaque incomplete gzip bytes")
                (capture_dir / "ssh.stderr.partial").write_bytes(b"CPU-only interruption")
                raise InterruptedError("CPU-only transport interruption")
            prepare = lambda *_: (config, binding, evidence)
            with mock.patch.object(c.k, "require_registered"):
                with self.assertRaises(InterruptedError):
                    c.run_campaign(plan, path, prepare=prepare, runner=interrupted)
                never = mock.Mock()
                with self.assertRaisesRegex(ValueError, "no automatic retry"):
                    c.run_campaign(plan, path, prepare=prepare, runner=never)
                never.assert_not_called()
            partial = list(Path(config["local"]["state_dir"]).glob("timing/attempts/*/ssh.stdout.partial"))
            self.assertEqual(partial[0].read_bytes(), b"opaque incomplete gzip bytes")

    def test_proof_supervisor_and_artifact_tamper_refused(self):
        with tempfile.TemporaryDirectory(prefix="pipeline-tamper-CPU-") as temporary:
            plan, config, binding, evidence, path = fixture(temporary)
            job = c.jobs(plan)[0]
            with mock.patch.object(c.k, "validate_completed_record", side_effect=synthetic_scientific_validator, create=True):
                for field, value in (("supervisor_closed", False), ("public_proof", {"CPU_ONLY_TAMPER": True})):
                    files = unit_files(plan, config, binding, job)
                    record = json.loads(files["record.json"])
                    record[field] = value
                    files["record.json"] = c.k.canonical(record)
                    with self.assertRaisesRegex(ValueError, "source proof"):
                        c.accept_transport(plan, config, binding, evidence, *job, files)
                files = unit_files(plan, config, binding, job)
                files["record-artifacts/fixture.cubin"] = b"CPU tamper"
                with self.assertRaisesRegex(ValueError, "artifact"):
                    c.accept_transport(plan, config, binding, evidence, *job, files)
                files = unit_files(plan, config, binding, job)
                record = json.loads(files["record.json"])
                record["compiled_artifacts"] = {}
                files["record.json"] = c.k.canonical(record)
                files.pop("record-artifacts/fixture.cubin")
                with self.assertRaisesRegex(ValueError, "lacks actual compiled"):
                    c.accept_transport(plan, config, binding, evidence, *job, files)

    def test_tar_security_and_only_public_remote_entry(self):
        for name in ("../escape", "/absolute", "a\\b"):
            with self.assertRaises(ValueError):
                c.unpack(archive({name: b"CPU"}))
        ast.parse(c.REMOTE_CODE)
        self.assertNotIn("_worker", c.REMOTE_CODE)
        self.assertNotIn("flock", c.REMOTE_CODE)
        self.assertIn("'qualify'", c.REMOTE_CODE)

    def test_real_pure_record_validator_rejects_wrong_work_or_missing_period(self):
        """Actual stdlib schema gate with fabricated metadata; no measured evidence."""
        with tempfile.TemporaryDirectory(prefix="pipeline-schema-CPU-") as temporary:
            plan, config, binding, evidence, _ = fixture(temporary)
            job = c.jobs(plan)[0]
            files = unit_files(plan, config, binding, job)
            self.assertEqual(c.accept_transport(plan, config, binding, evidence, *job, files)[0], 0)
            for field in ("norm_calls", "graph_replays"):
                changed = dict(files)
                record = json.loads(files["record.json"])
                record["periods"][0][field] += 1
                changed["record.json"] = c.k.canonical(record)
                with self.assertRaisesRegex(ValueError, "Timing period"):
                    c.accept_transport(plan, config, binding, evidence, *job, changed)
            record = json.loads(files["record.json"])
            record["periods"].pop()
            files["record.json"] = c.k.canonical(record)
            with self.assertRaisesRegex(ValueError, "four frozen"):
                c.accept_transport(plan, config, binding, evidence, *job, files)
            plan, config, binding, evidence, _ = fixture(temporary, "pilot")
            job = c.jobs(plan, "pilot")[0]
            self.assertEqual(c.accept_transport(plan, config, binding, evidence, *job, unit_files(plan, config, binding, job))[0], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
