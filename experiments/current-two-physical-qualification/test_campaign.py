"""CPU-only synthetic coordinator tests; no Torch, SSH, GPU or scientific exports."""
import ast
import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import campaign as c


def synthetic(temporary):
    root = Path(temporary).resolve()
    plan = copy.deepcopy(c.k.load_plan())
    # Deliberately synthetic registration. Tests mock require_registered; this
    # boolean is never a real issue/source-pin/build or GPU authorization.
    plan["registered"] = True
    local = {name: str(root / name) for name in
             ("source_pin", "build_manifest", "source_identity", "state_dir", "results_dir")}
    remote = dict(lab=c.LAB, primary_prefix=c.PRIMARY, cuda_prefix=str(c.DATA / "cuda-CPU-FIXTURE"),
                  upstream_source=str(c.DATA / "source-CPU-FIXTURE"), extension=str(c.DATA / "build/_C_stable_libtorch.so"),
                  source_pin=str(c.DATA / "pin.json"), build_manifest=str(c.DATA / "manifest.json"),
                  output_dir=str(c.DATA / "qualification/CPU-FIXTURE-NOT-EXECUTED"))
    config = dict(schema_version=1, reviewed=True,
                  review_url="https://github.com/hyscodebase/h100-rmsnorm-lab/issues/999999", host=c.HOST,
                  local=local, remote=remote, runtime_environment=c.expected_environment(remote))
    config_path = root / "config.json"
    config_path.write_bytes(c.k.canonical(config))
    binding = dict(schema_version=1, study_id=plan["study_id"], binding_sha256="a" * 64,
                   plan_sha256="b" * 64, pin_sha256="c" * 64, manifest_sha256="d" * 64,
                   source_identity_sha256="e" * 64, extension_sha256="f" * 64,
                   qualification_revision="1" * 40, prior_native_summary_sha256="2" * 64,
                   prior_current_summary_sha256="9" * 64,
                   prior_positive_summary_sha256="a" * 64,
                   prior_positive_matched_audit_sha256="b" * 64,
                   controller={name: "3" * 64 for name in c.k.CONTROL_NAMES}, source_files={})
    manifest = dict(software=dict(torch="2.14.0+cu126", torch_cuda="12.6", python="3.12.16", triton="3.8.0"),
                    gpu=dict(name="NVIDIA H100 80GB HBM3", uuid="GPU-1234", driver="550.144.03", device_count=1,
                             compute_capability=[9, 0], total_memory_bytes=80_000_000_000))
    evidence = dict(manifest=manifest, identity={"CPU_ONLY_SYNTHETIC": True})
    return plan, config, binding, evidence, config_path


def archive(files):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as tar:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
    return output.getvalue()


def unit_files(plan, config, binding, evidence, rows, seed, code=0):
    unit = c.PurePosixPath(config["remote"]["output_dir"]) / c.key(plan, rows, seed)
    transport = dict(schema_version=1, cli_returncode=code, timed_out=False, rows=rows, seed=seed,
                     remote_record_path=str(unit / "record.json"), pin_sha256=binding["pin_sha256"],
                     manifest_sha256=binding["manifest_sha256"], controller=binding["controller"],
                     public_supervisor_environment=config["runtime_environment"])
    files = {"transport.json": c.k.canonical(transport), "cli.stdout": b"CPU-only synthetic stdout\n", "cli.stderr": b""}
    if code not in (0, 2):
        files["record.json"] = c.k.canonical(dict(status="runtime_rejection", candidate_call_count=3,
                                                 baseline_call_count=4, supervisor_closed=True))
        return files
    binary, ptx = b"CPU-ONLY-NOT-A-CUBIN", b"CPU-ONLY-NOT-PTX"
    cubin_sha, ptx_sha = c.k.sha(binary), c.k.sha(ptx)
    metadata = dict(num_warps=2, artifact_sha256=dict(cubin=cubin_sha, ptx=ptx_sha), unavailable={"sass": "CPU fixture"}, n_regs=12)
    cases, observations = [], []
    for name in plan["fixtures"]:
        passes = []
        for index in range(plan["passes_per_fixture"]):
            negative = code == 2 and name == plan["fixtures"][0] and index == 0
            output = ["4" * 64, "5" * 64]
            candidate = ["6" * 64 if negative else output[0], output[1]]
            passes.append(dict(pass_index=index, phase="first_pass_codegen_capture" if index == 0 else "post_binary_recheck",
                               candidate_cubin_sha256=cubin_sha,
                               baseline_pointers=dict(input=16, residual=100_000_000, weight=200_000_000),
                               candidate_pointers=dict(input=300_000_000, residual=400_000_000, weight=500_000_000),
                               output_sha256=dict(baseline=output, candidate=candidate),
                               bit_mismatches=dict(normalized_output=1 if negative else 0, updated_residual=0),
                               first_differences={"normalized_output": dict(row=0, column=0, baseline_bits=0, candidate_bits=1)} if negative else {},
                               passed=not negative))
            observations.append(dict(fixture=name, pass_index=index, **metadata))
        cases.append(dict(fixture=name, input_sha256=["7" * 64] * 3, passes=passes,
                          passed=all(item["passed"] for item in passes)))
    record = dict(study_id=plan["study_id"], rows=rows, width=plan["width"], seed=seed, dtype=plan["dtype"], epsilon=plan["epsilon"],
                  status="qualified" if code == 0 else "numerical_rejection", gate_passed=code == 0,
                  qualification_proof={name: binding[name] for name in
                                       ("qualification_revision", "pin_sha256", "prior_native_summary_sha256",
                                        "prior_current_summary_sha256", "prior_positive_summary_sha256",
                                        "prior_positive_matched_audit_sha256")},
                  plan_sha256=binding["plan_sha256"], source_identity_sha256=binding["source_identity_sha256"],
                  source_identity=evidence["identity"], build_manifest_sha256=binding["manifest_sha256"],
                  build_manifest=evidence["manifest"], extension_sha256=binding["extension_sha256"],
                  performance_collection=False, supervisor_closed=True, supervisor_returncode=code,
                  started_utc="2026-01-01T00:00:00+00:00", finished_utc="2026-01-01T00:00:01+00:00",
                  supervisor_closed_utc="2026-01-01T00:00:02+00:00", runtime_stage="all_fixture_passes_completed",
                  environment={**evidence["manifest"]["gpu"], **evidence["manifest"]["software"]},
                  loaded_schema="_C::fused_add_rms_norm(Tensor! input, Tensor! residual, Tensor? weight, float epsilon) -> ()",
                  dispatch_scope="CPU-only synthetic observation, not runtime proof", fixtures=cases,
                  candidate_call_count=16, baseline_call_count=16, candidate_codegen=metadata, codegen_observations=observations,
                  compiled_artifacts={})
    for kind, data in (("ptx", ptx), ("cubin", binary)):
        name = cubin_sha + "-" + c.k.sha(data) + "." + kind
        files["record-artifacts/" + name] = data
        record["compiled_artifacts"][name] = dict(path=str(unit / "record-artifacts" / name), sha256=c.k.sha(data))
    files["record.json"] = c.k.canonical(record)
    return files


class CampaignTests(unittest.TestCase):
    def test_false_guard_precedes_config_and_runner(self):
        plan = copy.deepcopy(c.k.load_plan())
        plan["registered"] = False  # Explicit negative fixture, not live-state evidence.
        prepare, runner = unittest.mock.Mock(), unittest.mock.Mock()
        with self.assertRaisesRegex(ValueError, "registered=false"):
            c.run_campaign(plan, Path("does-not-exist"), prepare=prepare, runner=runner)
        prepare.assert_not_called()
        runner.assert_not_called()

    def test_dryrun_plan_fixtures_never_contact_subprocess(self):
        actual = c.k.load_plan()
        for registered in (False, True):
            plan = copy.deepcopy(actual)
            plan["registered"] = registered
            with self.subTest(registered=registered), patch.object(c.k, "load_plan", return_value=plan), \
                    patch.object(c.subprocess, "run", side_effect=AssertionError("No subprocess in dryrun")), \
                    redirect_stdout(io.StringIO()) as out:
                self.assertEqual(c.main(["--dry-run"]), 0)
            result = json.loads(out.getvalue())
            self.assertIs(result["registered"], registered)
            self.assertEqual(result["planned_calls_per_implementation"], 256)
            self.assertEqual(len(result["units"]), 16)

    def test_local_config_paths_and_missing_pin_refuse_before_git(self):
        with tempfile.TemporaryDirectory(prefix="qualification-campaign-CPU-") as temp:
            plan, config, binding, evidence, config_path = synthetic(temp)
            self.assertEqual(c.load_config(config_path, Path(temp))[0], config)
            with patch.object(c.k, "require_registered"), patch.object(c.k, "git") as git:
                with self.assertRaises(FileNotFoundError):
                    c.prepare_binding(plan, config_path, Path(temp))
                git.assert_not_called()
            config["remote"]["lab"] = "/root/Data/h100-vllm034-cu126/other"
            config_path.write_bytes(c.k.canonical(config))
            with self.assertRaisesRegex(ValueError, "dedicated"):
                c.load_config(config_path, Path(temp))

    def test_only_actual_upstream_source_may_use_exact_tmp_path(self):
        with tempfile.TemporaryDirectory(prefix="qualification-source-path-CPU-") as temp:
            _, config, _, _, path = synthetic(temp)
            config["remote"]["upstream_source"] = "/tmp/h100-vllm034-cu126/src/vllm"
            path.write_bytes(c.k.canonical(config))
            self.assertEqual(c.load_config(path, Path(temp))[0]["remote"]["upstream_source"], c.UPSTREAM_LOCAL_DISK)
            for field, value in (("upstream_source", "/tmp/other/vllm"),
                                 ("upstream_source", "/tmp/h100-vllm034-cu126/src/vllm-other"),
                                 ("upstream_source", "/tmp/h100-vllm034-cu126/src/vllm/"),
                                 ("upstream_source", "/tmp/h100-vllm034-cu126/src/../src/vllm"),
                                 ("lab", "/tmp/h100-vllm034-cu126/src/vllm"),
                                 ("source_pin", "/tmp/h100-vllm034-cu126/src/vllm/pin.json"),
                                 ("extension", "/tmp/h100-vllm034-cu126/src/vllm/_C_stable_libtorch.so")):
                changed = copy.deepcopy(config)
                changed["remote"][field] = value
                path.write_bytes(c.k.canonical(changed))
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "canonical path under"):
                    c.load_config(path, Path(temp))

    def test_git_safelist_is_exact_process_scoped_lab_and_receipt_bound(self):
        with tempfile.TemporaryDirectory(prefix="qualification-git-environment-CPU-") as temp:
            plan, config, binding, evidence, path = synthetic(temp)
            env = config["runtime_environment"]
            self.assertEqual({name: value for name, value in env.items() if name.startswith("GIT_")},
                             dict(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="safe.directory", GIT_CONFIG_VALUE_0=c.LAB))
            request = c.request_for(plan, config, binding, 256, 6500)
            self.assertEqual(request["environment"], env)
            for field, value in (("GIT_CONFIG_COUNT", None), ("GIT_CONFIG_KEY_0", None), ("GIT_CONFIG_VALUE_0", None),
                                 ("GIT_CONFIG_COUNT", "2"), ("GIT_CONFIG_KEY_0", "safe.directory.*"),
                                 ("GIT_CONFIG_VALUE_0", "*"), ("GIT_CONFIG_VALUE_0", c.LAB + "-other")):
                changed = copy.deepcopy(config)
                if value is None:
                    del changed["runtime_environment"][field]
                else:
                    changed["runtime_environment"][field] = value
                path.write_bytes(c.k.canonical(changed))
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "runtime environment differs"):
                    c.load_config(path, Path(temp))
            files = unit_files(plan, config, binding, evidence, 256, 6500)
            transport = json.loads(files["transport.json"])
            transport["public_supervisor_environment"]["GIT_CONFIG_VALUE_0"] = "*"
            files["transport.json"] = c.k.canonical(transport)
            with self.assertRaisesRegex(ValueError, "environment differs"):
                c.accept_transport(plan, config, binding, evidence, 256, 6500, files)

    def test_manifest_binding_wrong_hash_refused(self):
        with tempfile.TemporaryDirectory(prefix="qualification-campaign-CPU-") as temp:
            plan, config, binding, evidence, config_path = synthetic(temp)
            source = {name: {field: value for field, value in plan[name].items() if field != "entrypoint"}
                      for name in ("candidate", "fixture_origins")}
            source["upstream"] = dict(revision=c.k.UPSTREAM, target="_C_stable_libtorch",
                                      critical_sources={plan["upstream"]["kernel_path"]: dict(git_blob=c.k.KERNEL_BLOB)})
            pin = dict(study_id=plan["study_id"], upstream_revision=c.k.UPSTREAM, qualification_revision="1" * 40,
                       build_manifest_sha256="0" * 64, source_identity_sha256=c.k.sha(c.k.canonical(source)),
                       controller=binding["controller"], extension_sha256="1" * 64)
            for name, value in (("source_pin", pin), ("source_identity", source), ("build_manifest", {"CPU_ONLY": True})):
                Path(config["local"][name]).write_bytes(c.k.canonical(value))
            with patch.object(c.k, "require_registered"), patch.object(c.k, "local_sources", return_value={name: source[name] for name in ("candidate", "fixture_origins")}), patch.object(c.k, "git") as git:
                with self.assertRaisesRegex(ValueError, "binding differs"):
                    c.prepare_binding(plan, config_path, Path(temp))
                git.assert_not_called()

    def test_frozen_coordinator_bytes_and_pin_refused_before_ssh(self):
        """Synthetic local Git responses, actual binding logic; never real registration."""
        with tempfile.TemporaryDirectory(prefix="qualification-frozen-coordinator-CPU-") as temporary:
            root = Path(temporary).resolve()
            plan, config, _, _, config_path = synthetic(root)
            native = dict(registered=True, state="complete", timing_units=16, registered_timing_units=16,
                          qualification_units=4, registered_qualification_units=4, complete_arm_sets=4,
                          registered_arm_sets=4, campaign_revision=c.k.NATIVE_REVISION,
                          observed_controller_counts={c.k.NATIVE_REVISION: 20},
                          historical_revision=plan["fixture_origins"]["revision"], observation_profile="window_only",
                          primary_cpu_scope="historical_collect_window", missing_units=[], failed_units=[])
            native_bytes = c.k.canonical(native)
            prior_current = dict(
                schema_version=1, study_id="current-vllm-qualification-20261201", dataset_state="complete",
                registered=True, registered_units=8, observed_units=8, qualification_passed=False,
                unit_outcomes={"numerical_rejection": 8},
                counts=dict(first_pass_fixture_comparisons=64, matched_recheck_comparisons=64,
                            paired_comparisons_including_rechecks=128, baseline_operator_invocations=128,
                            candidate_operator_invocations=128, combined_norm_operator_invocations=256),
                repeated_pass_agreement=dict(
                    paired_cases=64, all_pairs_identical=True,
                    matching_cases=dict(mismatch_counts=64, first_differences=64,
                                        baseline_output_hashes=64, candidate_output_hashes=64,
                                        candidate_cubin_hashes=64)),
                performance_collection=False,
                source=dict(qualification_revision="9" * 40, upstream_revision=c.k.UPSTREAM,
                            candidate_revision=plan["fixture_origins"]["revision"],
                            manifest_sha256="7" * 64, extension_sha256="8" * 64),
                units=[dict(rows=rows, seed=seed, status="numerical_rejection", gate_passed=False,
                            supervisor_closed=True, supervisor_returncode=2,
                            baseline_call_count=16, candidate_call_count=16)
                       for rows in (256, 512, 1024, 2048) for seed in (6500, 6501)])
            prior_current_bytes = c.k.canonical(prior_current)
            plan["registration"].update(issue_url="https://github.com/hyscodebase/h100-rmsnorm-lab/issues/999999",
                                        prior_native_publication_revision="a" * 40,
                                        prior_native_summary_sha256=c.k.sha(native_bytes),
                                        prior_native_review_url="https://github.com/hyscodebase/h100-rmsnorm-lab/pull/999999",
                                        prior_current_publication_revision="9" * 40,
                                        prior_current_summary_sha256=c.k.sha(prior_current_bytes),
                                        prior_current_qualification_revision="9" * 40,
                                        prior_current_summary_path="results/current-vllm-qualification/summary.json",
                                        prior_current_review_url="https://github.com/hyscodebase/h100-rmsnorm-lab/pull/999998")
            coordinator = "experiments/current-two-physical-qualification/campaign.py"
            required = {"experiments/current-two-physical-qualification/" + name for name in
                        ("PLAN.md", "plan.json", "contract.py", "cli.py", "fixtures.py", "qualification.py", "gpu_lock.py", "campaign.py")}
            self.assertTrue(required.issubset(set(c.k.CONTROL_NAMES)))
            self.assertTrue(all(name.startswith("experiments/current-two-physical-qualification/")
                                for name in c.k.CONTROL_NAMES))
            self.assertIn(coordinator, c.k.CONTROL_NAMES)
            frozen = {}
            for name in c.k.CONTROL_NAMES:
                data = Path(c.__file__).read_bytes() if name == coordinator else b"CPU-only frozen fixture: " + name.encode()
                if name.endswith("/plan.json"):
                    data = c.k.canonical(plan)
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                frozen[name] = data
            native_name = "results/wait-replay-factorial/summary.json"
            (root / native_name).parent.mkdir(parents=True)
            (root / native_name).write_bytes(native_bytes)
            current_name = plan["registration"]["prior_current_summary_path"]
            (root / current_name).parent.mkdir(parents=True, exist_ok=True)
            (root / current_name).write_bytes(prior_current_bytes)
            source = {name: dict(revision=plan[name]["revision"], sources=plan[name]["sources"])
                      for name in ("candidate", "fixture_origins")}
            identity = dict(**source, upstream=dict(revision=c.k.UPSTREAM, target="_C_stable_libtorch",
                            critical_sources={plan["upstream"]["kernel_path"]: dict(git_blob=c.k.KERNEL_BLOB)}))
            manifest = dict(schema_version=1, build_kind="unmodified_vllm_extension",
                            upstream=dict(revision=c.k.UPSTREAM, target="_C_stable_libtorch"),
                            source_identity_sha256=c.k.sha(c.k.canonical(identity)),
                            extension=dict(path=config["remote"]["extension"],
                                           sha256=plan["registration"]["prior_ablation_extension_sha256"]),
                            software=dict(torch="2.14.0+cu126", torch_cuda="12.6"))
            manifest_bytes = c.k.canonical(manifest)
            pin = dict(study_id=plan["study_id"], qualification_revision="1" * 40, upstream_revision=c.k.UPSTREAM,
                       build_manifest_sha256=c.k.sha(manifest_bytes), extension_sha256=manifest["extension"]["sha256"],
                       source_identity_sha256=manifest["source_identity_sha256"],
                       controller={name: c.k.sha(data) for name, data in frozen.items()})
            Path(config["local"]["source_pin"]).write_bytes(c.k.canonical(pin))
            Path(config["local"]["build_manifest"]).write_bytes(manifest_bytes)
            Path(config["local"]["source_identity"]).write_bytes(c.k.canonical(identity))
            def fake_git(_root, *args):
                if args == ("config", "--get", "rmsnorm.host"):
                    return b"traithon-h100\n"
                self.assertEqual(args[:2], ("cat-file", "blob"))
                revision, name = args[2].split(":", 1)
                if name == native_name: return native_bytes
                if name == current_name: return prior_current_bytes
                return frozen[name]
            prepare = lambda p, path: c.prepare_binding(p, path, root=root)
            never = unittest.mock.Mock(side_effect=AssertionError("Must refuse before SSH"))
            positive = (b"CPU-only synthetic positive summary gate response", b"CPU-only synthetic matched audit gate response")
            with patch.object(c.k, "local_sources", return_value=source), patch.object(c.k, "git", side_effect=fake_git), \
                    patch.object(c.k, "prior_positive_closure", return_value=positive) as positive_gate:
                # A matching fixture passes the actual CPU binding gate first.
                _, binding, _ = prepare(plan, config_path)
                self.assertEqual(binding["controller"][coordinator], binding["coordinator_sha256"])
                self.assertEqual(binding["prior_positive_summary_sha256"], c.k.sha(positive[0]))
                self.assertEqual(binding["prior_positive_matched_audit_sha256"], c.k.sha(positive[1]))
                positive_gate.assert_called_once_with(plan, root)
                # Both new files agree with one another, but that is insufficient:
                # the actual C baseline must remain the qualified predecessor ELF.
                with self.subTest(changed="self_consistent_different_elf"):
                    changed_manifest, changed_pin = copy.deepcopy(manifest), copy.deepcopy(pin)
                    changed_manifest["extension"]["sha256"] = "e" * 64
                    changed_manifest_bytes = c.k.canonical(changed_manifest)
                    changed_pin.update(extension_sha256="e" * 64,
                                       build_manifest_sha256=c.k.sha(changed_manifest_bytes))
                    self.assertEqual(changed_pin["extension_sha256"], changed_manifest["extension"]["sha256"])
                    self.assertEqual(changed_pin["build_manifest_sha256"], c.k.sha(changed_manifest_bytes))
                    Path(config["local"]["source_pin"]).write_bytes(c.k.canonical(changed_pin))
                    Path(config["local"]["build_manifest"]).write_bytes(changed_manifest_bytes)
                    try:
                        with self.assertRaisesRegex(ValueError, "qualified positive predecessor ELF"):
                            c.run_campaign(plan, config_path, prepare=prepare, runner=never)
                        never.assert_not_called()
                        self.assertFalse(Path(config["local"]["state_dir"]).exists())
                    finally:
                        Path(config["local"]["source_pin"]).write_bytes(c.k.canonical(pin))
                        Path(config["local"]["build_manifest"]).write_bytes(manifest_bytes)
                with patch.object(c.k, "prior_positive_closure", side_effect=ValueError("Synthetic positive predecessor refused")):
                    with self.assertRaisesRegex(ValueError, "positive predecessor refused"):
                        c.run_campaign(plan, config_path, prepare=prepare, runner=never)
                never.assert_not_called()
                for changed in ("working_bytes", "pin_digest"):
                    with self.subTest(changed=changed):
                        (root / coordinator).write_bytes(frozen[coordinator])
                        pin["controller"][coordinator] = c.k.sha(frozen[coordinator])
                        if changed == "working_bytes":
                            (root / coordinator).write_bytes(frozen[coordinator] + b"\n# CPU-only tamper\n")
                        else:
                            pin["controller"][coordinator] = "0" * 64
                        Path(config["local"]["source_pin"]).write_bytes(c.k.canonical(pin))
                        with self.assertRaisesRegex(ValueError, "Local controller differs.*campaign.py"):
                            c.run_campaign(plan, config_path, prepare=prepare, runner=never)
                never.assert_not_called()
            self.assertFalse(Path(config["local"]["state_dir"]).exists())

    def test_rc2_stops_before_next_unit_and_resume_keeps_negative_without_launch(self):
        with tempfile.TemporaryDirectory(prefix="qualification-campaign-CPU-") as temp:
            plan, config, binding, evidence, path = synthetic(temp)
            seen = []
            def runner(request, _, **_kwargs):
                seen.append((request["rows"], request["seed"]))
                code = 2 if len(seen) == 1 else 0
                return dict(returncode=0, timed_out=False, stderr=b"", stdout=archive(unit_files(plan, config, binding, evidence, *seen[-1], code)))
            prepare = lambda *_: (config, binding, evidence)
            with patch.object(c.k, "require_registered"):
                result, code = c.run_campaign(plan, path, prepare=prepare, runner=runner)
                self.assertEqual((result["completed_units"], result["numerical_rejections"], code), (1, 1, 2))
                self.assertEqual(result["observed_calls_per_implementation"], 16)
                self.assertFalse(result['next_unit_started'])
                self.assertEqual(c.local_status(plan,config)['state'],'numerical_rejection')
                never = unittest.mock.Mock(side_effect=AssertionError("No repeated unit"))
                c.run_campaign(plan, path, prepare=prepare, runner=never)
                never.assert_not_called()
                changed = dict(binding, manifest_sha256="9" * 64)
                with self.assertRaisesRegex(ValueError, "Resume refused"):
                    c.run_campaign(plan, path, prepare=lambda *_: (config, changed, evidence), runner=never)
            self.assertEqual(len(seen), 1)

    def test_rc1_preserved_and_aborts_without_retry(self):
        with tempfile.TemporaryDirectory(prefix="qualification-campaign-CPU-") as temp:
            plan, config, binding, evidence, path = synthetic(temp)
            calls = []
            def runner(request, _, **_kwargs):
                calls.append(request)
                return dict(returncode=0, timed_out=False, stderr=b"", stdout=archive(unit_files(plan, config, binding, evidence, request["rows"], request["seed"], 1)))
            prepare = lambda *_: (config, binding, evidence)
            with patch.object(c.k, "require_registered"):
                with self.assertRaisesRegex(ValueError, "runtime/provenance"):
                    c.run_campaign(plan, path, prepare=prepare, runner=runner)
                with self.assertRaisesRegex(ValueError, "no retry"):
                    c.run_campaign(plan, path, prepare=prepare, runner=runner)
            self.assertEqual(len(calls), 1)
            partial = list(Path(config["local"]["state_dir"]).glob("attempts/*/downloaded/record.json"))
            self.assertEqual(json.loads(partial[0].read_bytes())["candidate_call_count"], 3)

    def test_ambiguous_and_orphan_state_refuse_before_launch(self):
        with tempfile.TemporaryDirectory(prefix="qualification-campaign-CPU-") as temp:
            plan, config, binding, evidence, path = synthetic(temp)
            state = Path(config["local"]["state_dir"])
            directory = state / "attempts" / "CPU-incomplete"
            directory.mkdir(parents=True)
            self.assertEqual(c.local_status(plan, config)["state"], "review_required")
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                c.resume_records(plan, config, binding, evidence)
            directory.rmdir()
            (state / "attempts").rmdir()
            dest = Path(config["local"]["results_dir"]) / "records" / "orphan.json"
            dest.parent.mkdir(parents=True)
            dest.write_text("CPU fixture")
            with self.assertRaisesRegex(ValueError, "without original"):
                c.resume_records(plan, config, binding, evidence)

    def test_pause_only_after_accepted_unit(self):
        with tempfile.TemporaryDirectory(prefix="qualification-campaign-CPU-") as temp:
            plan, config, binding, evidence, path = synthetic(temp)
            calls = []
            def runner(request, _, **_kwargs):
                calls.append(request)
                c.write_json(Path(config["local"]["state_dir"]) / "PAUSED", {"CPU_ONLY": True})
                return dict(returncode=0, timed_out=False, stderr=b"", stdout=archive(unit_files(plan, config, binding, evidence, request["rows"], request["seed"])))
            with patch.object(c.k, "require_registered"):
                result, code = c.run_campaign(plan, path, prepare=lambda *_: (config, binding, evidence), runner=runner)
            self.assertEqual((result["state"], result["completed_units"], len(calls)), ("paused", 1, 1))

    def test_completed_record_tamper_refused(self):
        with tempfile.TemporaryDirectory(prefix="qualification-campaign-CPU-") as temp:
            plan, config, binding, evidence, _ = synthetic(temp)
            for field, replacement in (("supervisor_closed", False), ("candidate_call_count", 0), ("plan_sha256", "0" * 64)):
                files = unit_files(plan, config, binding, evidence, 256, 6500)
                record = json.loads(files["record.json"])
                record[field] = replacement
                files["record.json"] = c.k.canonical(record)
                with self.assertRaises(ValueError):
                    c.accept_transport(plan, config, binding, evidence, 256, 6500, files)
            files = unit_files(plan, config, binding, evidence, 256, 6500)
            artifact = next(name for name in files if name.startswith("record-artifacts/"))
            files[artifact] = b"CPU-TAMPER"
            with self.assertRaisesRegex(ValueError, "artifact missing or changed"):
                c.accept_transport(plan, config, binding, evidence, 256, 6500, files)

    def test_volatile_optional_sass_error_does_not_change_codegen_identity(self):
        with tempfile.TemporaryDirectory(prefix="qualification-campaign-CPU-") as temp:
            plan, config, binding, evidence, _ = synthetic(temp)
            files = unit_files(plan, config, binding, evidence, 256, 6500)
            record = json.loads(files["record.json"])
            record["codegen_observations"][1]["unavailable"] = {"sass": "Different volatile error"}
            files["record.json"] = c.k.canonical(record)
            self.assertEqual(c.accept_transport(plan, config, binding, evidence, 256, 6500, files)[0], 0)

    def test_two_physical_launch_and_positive_predecessor_proof_are_required(self):
        with tempfile.TemporaryDirectory(prefix="two-physical-admission-CPU-") as temp:
            plan, config, binding, evidence, _ = synthetic(temp)
            files = unit_files(plan, config, binding, evidence, 256, 6500)
            self.assertEqual(c.accept_transport(plan, config, binding, evidence, 256, 6500, files)[0], 0)
            for changed in ("num_warps", "prior_positive_summary_sha256", "prior_positive_matched_audit_sha256"):
                tampered = copy.deepcopy(files)
                record = json.loads(tampered["record.json"])
                if changed == "num_warps":
                    record["candidate_codegen"]["num_warps"] = 8
                else:
                    record["qualification_proof"][changed] = "0" * 64
                tampered["record.json"] = c.k.canonical(record)
                with self.subTest(changed=changed), self.assertRaises(ValueError):
                    c.accept_transport(plan, config, binding, evidence, 256, 6500, tampered)

    def test_archive_paths_links_and_duplicate_members_refused(self):
        for name in ("../escape", "/absolute", "record-artifacts/../../escape", "a\\b"):
            with self.assertRaises(ValueError):
                c.unpack(archive({name: b"CPU"}))
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode="w:gz") as tar:
            symlink = tarfile.TarInfo("record.json")
            symlink.type = tarfile.SYMTYPE
            symlink.linkname = "/etc/passwd"
            tar.addfile(symlink)
        with self.assertRaises(ValueError):
            c.unpack(data.getvalue())
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode="w:gz") as tar:
            for _ in range(2):
                item = tarfile.TarInfo("cli.stdout")
                item.size = 1
                tar.addfile(item, io.BytesIO(b"x"))
        with self.assertRaises(ValueError):
            c.unpack(data.getvalue())

    def test_interrupted_ssh_capture_preserves_partial_bytes_without_network(self):
        with tempfile.TemporaryDirectory(prefix="qualification-campaign-CPU-") as temp:
            plan, config, binding, evidence, _ = synthetic(temp)
            request = c.request_for(plan, config, binding, 256, 6500)
            def interrupted(command, **kwargs):
                self.assertEqual(command[0], "ssh")
                kwargs["stdout"].write(b"CPU-only incomplete archive")
                kwargs["stderr"].write(b"CPU-only interrupted stderr")
                raise KeyboardInterrupt()
            with patch.object(c.subprocess, "run", side_effect=interrupted):
                with self.assertRaises(KeyboardInterrupt):
                    c.ssh_unit(request, config, capture_dir=Path(temp))
            self.assertEqual((Path(temp) / "ssh.stdout.partial").read_bytes(), b"CPU-only incomplete archive")
            self.assertEqual((Path(temp) / "ssh.stderr.partial").read_bytes(), b"CPU-only interrupted stderr")

    def test_actual_environment_mismatch_refused(self):
        with tempfile.TemporaryDirectory(prefix="qualification-campaign-CPU-") as temp:
            plan, config, binding, evidence, _ = synthetic(temp)
            files = unit_files(plan, config, binding, evidence, 256, 6500)
            transport = json.loads(files["transport.json"])
            transport["public_supervisor_environment"]["LD_LIBRARY_PATH"] += ":/CUDA/stubs"
            files["transport.json"] = c.k.canonical(transport)
            with self.assertRaisesRegex(ValueError, "environment differs"):
                c.accept_transport(plan, config, binding, evidence, 256, 6500, files)

    def test_remote_program_is_finite_public_entry_only(self):
        ast.parse(c.REMOTE_CODE)
        self.assertNotIn("_worker", c.REMOTE_CODE)
        self.assertNotIn("flock", c.REMOTE_CODE)
        self.assertIn("'qualify'", c.REMOTE_CODE)
        self.assertNotIn("for rows", c.REMOTE_CODE)


if __name__ == "__main__":
    unittest.main(verbosity=2)
