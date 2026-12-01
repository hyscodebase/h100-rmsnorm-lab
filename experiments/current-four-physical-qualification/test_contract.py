"""CPU-only guard tests. Synthetic manifest/ELF artifacts are never loaded or GPU evidence."""
import argparse
import copy
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import cli
import contract as k
import gpu_lock
import qualification


class SourceAndRegistration(unittest.TestCase):
    def setUp(self):
        self.plan = k.load_plan()

    def test_false_registration_fixture_is_disabled_before_any_runtime_path(self):
        # Deliberately disabled CPU fixture, independent of live registration.
        plan = copy.deepcopy(self.plan)
        plan["registered"] = False
        with self.assertRaisesRegex(ValueError, "registered=false"):
            cli.qualify(plan, argparse.Namespace())
        with self.assertRaisesRegex(ValueError, "registered=false"):
            qualification._run_prepared(plan, {}, {}, 256, 6500, {}, {}, checkpoint=lambda: None)
        with self.assertRaisesRegex(ValueError, "registered=false"):
            k.frozen_gate(plan, Path("/missing/pin"), {}, {})
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("triton", sys.modules)

    def test_truthy_registration_is_not_registration(self):
        for flag in (1, "true", "false"):
            plan = copy.deepcopy(self.plan)
            plan["registered"] = flag
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "registered=false"):
                k.require_registered(plan)

    def test_registration_alone_does_not_supply_review_or_pin(self):
        plan = copy.deepcopy(self.plan)
        plan["registered"] = True
        # Missing review is a fixture condition, never inferred from the live plan.
        plan["registration"] = dict(issue_url=None, prior_native_publication_revision=None,
                                    prior_native_summary_sha256=None, prior_native_review_url=None,
                                    prior_current_publication_revision=None, prior_current_summary_sha256=None,
                                    prior_current_qualification_revision=None, prior_current_summary_path=None,
                                    prior_current_review_url=None)
        with self.assertRaisesRegex(ValueError, "issue"):
            k.require_registered(plan)
        plan["registration"] = copy.deepcopy(self.plan["registration"])
        with self.assertRaises(FileNotFoundError):
            k.frozen_gate(plan, Path("/missing/SYNTHETIC-source-pin.json"), {}, {})

    def test_actual_local_candidate_and_fixture_git_blobs(self):
        observed = k.local_sources(self.plan)
        self.assertEqual(observed["candidate"]["sources"], self.plan["candidate"]["sources"])
        self.assertEqual(len(observed["fixture_origins"]["sources"]), 2)

    def test_wrong_candidate_hash_is_rejected(self):
        plan = copy.deepcopy(self.plan)
        source = next(iter(plan["candidate"]["sources"].values()))
        source["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Literal Git source"):
            k.local_sources(plan)

    def test_missing_candidate_source_is_rejected(self):
        plan = copy.deepcopy(self.plan)
        plan["candidate"]["sources"] = {"experiments/current-vllm-rounding-ablation/ABSENT.py": {"git_blob": "a" * 40, "sha256": "b" * 64}}
        with self.assertRaisesRegex(ValueError, "Missing or unsafe"):
            k.local_sources(plan)

    def test_wrong_upstream_revision_is_rejected_without_fetch(self):
        with self.assertRaisesRegex(ValueError, "exactly the pinned"):
            k.upstream_sources(self.plan, k.ROOT)

    def test_every_critical_plan_semantic_is_hard_pinned(self):
        for field in k.SEMANTICS:
            changed = copy.deepcopy(self.plan)
            changed[field] = None
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "semantic constant"):
                k.validate_plan(changed)

    def test_plain_revision_dictionary_cannot_enter_internal_runtime(self):
        plan = copy.deepcopy(self.plan)
        plan["registered"] = True
        plan["registration"] = copy.deepcopy(self.plan["registration"])
        with self.assertRaisesRegex(ValueError, "internal verified frozen-gate"):
            qualification._run_prepared(plan, {}, {"qualification_revision": "a" * 40}, 256, 6500, {}, {}, checkpoint=lambda: None)
        self.assertNotIn("torch", sys.modules)

    def test_strict_known_native_closure(self):
        summary = dict(registered=True, state="complete", timing_units=16, registered_timing_units=16,
                       qualification_units=4, registered_qualification_units=4, complete_arm_sets=4,
                       registered_arm_sets=4, campaign_revision=k.NATIVE_REVISION,
                       observed_controller_counts={k.NATIVE_REVISION: 20},
                       historical_revision=k.SEMANTICS["fixture_origins"]["revision"],
                       observation_profile="window_only", primary_cpu_scope="historical_collect_window",
                       missing_units=[], failed_units=[])
        k.validate_native_closure(summary)
        for field in summary:
            changed = copy.deepcopy(summary)
            changed[field] = None
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "exact registered source/matrix"):
                k.validate_native_closure(changed)
        changed = dict(summary, timing_units=16.)
        with self.assertRaises(ValueError):
            k.validate_native_closure(changed)

    def test_optional_sass_errors_do_not_change_compiled_identity(self):
        left = dict(num_warps=8, artifact_sha256=dict(ptx="a", cubin="b", sass="c"), unavailable=dict(sass="volatile path one"))
        right = dict(num_warps=8, artifact_sha256=dict(ptx="a", cubin="b"), unavailable=dict(sass="volatile path two"))
        self.assertEqual(qualification.stable_codegen_identity(left), qualification.stable_codegen_identity(right))
        right["artifact_sha256"]["cubin"] = "changed"
        self.assertNotEqual(qualification.stable_codegen_identity(left), qualification.stable_codegen_identity(right))


class SyntheticBuildConsistency(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="current-four-physical-SYNTHETIC-CPU-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.plan = k.load_plan()
        self.sources = {"fixture": "SYNTHETIC CPU ONLY", "upstream": {"helper_worktree_diff_sha256": k.sha(b"")}}
        self.extension = self.root / "_C_stable_libtorch.synthetic.so"
        self.extension.write_bytes(b"\x7fELF" + b"SYNTHETIC NOT LOADABLE NOT A BUILD" * 3)
        # This is an isolated mock plan. The actual frozen plan remains pinned
        # to the published C ELF and is tested separately below.
        self.plan["registration"]["prior_ablation_extension_sha256"] = k.sha(self.extension.read_bytes())
        artifacts = {}
        for name in k.ARTIFACTS:
            path = self.root / (name + ".txt")
            path.write_bytes(b"" if name == "helper_diff" else b"SYNTHETIC CPU fixture, no build proof\n")
            artifacts[name] = dict(path=path.name, sha256=k.sha(path.read_bytes()))
        self.manifest = dict(
            schema_version=1, build_kind="unmodified_vllm_extension",
            upstream=dict(revision=k.UPSTREAM, target="_C_stable_libtorch"), source_identity_sha256=k.sha(k.canonical(self.sources)),
            extension=dict(path=self.extension.name, sha256=k.sha(self.extension.read_bytes())),
            software=dict(torch="2.14.0+cu126", torch_cuda="12.6", python=platform.python_version(), triton="SYNTHETIC"),
            toolchain=dict(nvcc_release="12.9", gcc_major=13, cuda_archs=["9.0"], batch_invariant=False,
                           nvcc_version="SYNTHETIC", cxx_version="SYNTHETIC", cmake_version="SYNTHETIC",
                           ninja_version="SYNTHETIC", cub_version="SYNTHETIC"),
            gpu=dict(name="NVIDIA H100 80GB HBM3", uuid="GPU-00000000-0000-0000-0000-000000000000",
                     driver="550.144.03", device_count=1, compute_capability=[9, 0], total_memory_bytes=80_000_000_000),
            dispatch_expectation=self.plan["dispatch_expectation"], artifacts=artifacts,
            ptx_unavailable_reason="SYNTHETIC fixture has no PTX", sass_unavailable_reason="SYNTHETIC fixture has no SASS")
        self.path = self.root / "SYNTHETIC-manifest.json"

    def check(self, manifest=None, plan=None):
        current = self.manifest if manifest is None else manifest
        self.path.write_text(json.dumps(current))
        # Synthetic-only fixture: pair its own fake manifest with itself. The
        # real source/build checks retain the published prior manifest bytes.
        with mock.patch.object(k, "prior_positive_build_manifest", return_value=k.canonical(current)):
            return k.check_build(self.plan if plan is None else plan, self.path, self.extension, self.sources)

    def test_synthetic_byte_consistency_only(self):
        result = self.check()
        self.assertEqual(result["extension"]["sha256"], k.sha(self.extension.read_bytes()))
        self.assertEqual(len(result["artifacts"]), len(k.ARTIFACTS))
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("triton", sys.modules)

    def test_missing_manifest_is_rejected(self):
        with self.assertRaises(FileNotFoundError):
            k.check_build(self.plan, self.root / "absent.json", self.extension, self.sources)

    def test_wrong_build_source_or_lane_is_rejected(self):
        changes = [
            ("source_identity_sha256", "0" * 64), ("build_kind", "extracted_proxy"),
            ("upstream", dict(revision="0" * 40, target="_C_stable_libtorch")),
        ]
        for field, value in changes:
            manifest = copy.deepcopy(self.manifest)
            manifest[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.check(manifest)
        for category, field, value in (("software", "torch", "2.7.1+cu128"),
                                        ("software", "torch_cuda", "12.9"),
                                        ("toolchain", "nvcc_release", "12.6"),
                                        ("toolchain", "cuda_archs", ["8.0"]),
                                        ("toolchain", "gcc_major", 12),
                                        ("toolchain", "batch_invariant", True),
                                        ("gpu", "driver", "999.0"), ("gpu", "device_count", 2)):
            manifest = copy.deepcopy(self.manifest)
            manifest[category][field] = value
            with self.subTest(category=category, field=field), self.assertRaises(ValueError):
                self.check(manifest)

    def test_c_baseline_dispatch_is_not_replaced_by_candidate_launch_metadata(self):
        published = json.loads((k.ROOT / "results/current-vllm-rounding-ablation/BUILD_MANIFEST.json").read_bytes())
        expected_c_dispatch = {
            "aligned_bf16": True,
            "block_size": 256,
            "proof_required_before_gpu": True,
            "vector_width": 8,
        }
        self.assertEqual(self.plan["dispatch_expectation"], expected_c_dispatch)
        self.assertEqual(published["dispatch_expectation"], expected_c_dispatch)
        self.assertEqual(self.plan["candidate_launch_expectation"]["physical_warps"], 4)
        manifest = copy.deepcopy(self.manifest)
        manifest["dispatch_expectation"] = self.plan["candidate_launch_expectation"]
        with self.assertRaisesRegex(ValueError, "dispatch expectation"):
            self.check(manifest)

    def test_actual_published_build_manifest_and_extension_are_pinned(self):
        plan = k.load_plan()
        data = k.prior_positive_build_manifest(plan)
        old = json.loads(data)
        self.assertEqual(old["extension"]["sha256"], "86163ea37b6c491815470e3852d2584b203eb18842a6273ed81fbe109500e32a")
        self.assertEqual(old["dispatch_expectation"], plan["dispatch_expectation"])

    def test_consistent_manifest_with_different_elf_hash_is_rejected(self):
        # The mock baseline returns exactly the proposed manifest, making it
        # self-consistent. The actual registered plan still requires the
        # authenticated positive-study ELF SHA, so another ELF is refused.
        manifest = copy.deepcopy(self.manifest)
        actual_plan = k.load_plan()
        with self.assertRaisesRegex(ValueError, "extension hash differs from the authenticated positive C baseline"):
            self.check(manifest, plan=actual_plan)

    def test_changed_extension_and_missing_artifact_are_rejected(self):
        self.extension.write_bytes(self.extension.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "changed build artifact extension"):
            self.check()
        self.manifest["extension"]["sha256"] = k.sha(self.extension.read_bytes())
        self.plan["registration"]["prior_ablation_extension_sha256"] = self.manifest["extension"]["sha256"]
        (self.root / "build_log.txt").unlink()
        with self.assertRaisesRegex(ValueError, "build_log"):
            self.check()

    def test_wrong_helper_diff_or_absent_binary_disposition_is_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        path = self.root / "different-helper.diff"
        path.write_text("SYNTHETIC nonempty difference")
        manifest["artifacts"]["helper_diff"] = dict(path=path.name, sha256=k.sha(path.read_bytes()))
        with self.assertRaisesRegex(ValueError, "exact upstream worktree diff"):
            self.check(manifest)

        manifest = copy.deepcopy(self.manifest)
        del manifest["ptx_unavailable_reason"]
        with self.assertRaisesRegex(ValueError, "extracted ptx"):
            self.check(manifest)


class PrivateHostLockAndTimeout(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="current-four-physical-lock-SYNTHETIC-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.environ = mock.patch.dict(os.environ, {"TMPDIR": str(self.root)}, clear=False)
        self.environ.start()
        self.addCleanup(self.environ.stop)
        self.old_fd = os.environ.pop(gpu_lock.INHERITED_FD, None)
        self.addCleanup(self.restore_fd)

    def restore_fd(self):
        os.environ.pop(gpu_lock.INHERITED_FD, None)
        if self.old_fd is not None:
            os.environ[gpu_lock.INHERITED_FD] = self.old_fd

    def child(self, body, *, environment=None, pass_fds=()):
        script = "import sys; sys.path.insert(0,sys.argv[1]); " + body
        return subprocess.Popen([sys.executable, "-u", "-c", script, str(k.HERE)],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                env=dict(os.environ) if environment is None else environment,
                                close_fds=True, pass_fds=pass_fds, start_new_session=True)

    def test_separate_process_collision_is_nonblocking(self):
        with gpu_lock.acquire():
            process = self.child("import gpu_lock; gpu_lock.acquire()")
            stdout, stderr = process.communicate(timeout=3)
            self.assertNotEqual(process.returncode, 0)
            self.assertIn(b"Shared host GPU lock is busy", stderr)

    def test_inherited_descriptor_reuses_lock_through_child_exit(self):
        with gpu_lock.acquire() as held:
            process = self.child("import gpu_lock; gpu_lock.acquire().retain_until_process_exit(); print('retained'); sys.stdin.read(1)",
                                 environment=held.child_environment(), pass_fds=(held.fd,))
            try:
                self.assertEqual(process.stdout.readline().strip(), b"retained")
                held.close()
                with self.assertRaisesRegex(ValueError, "lock is busy"):
                    gpu_lock.acquire()
            finally:
                process.communicate(input=b"x", timeout=3)
        with gpu_lock.acquire():
            pass

    def test_manual_worker_lifetime_lock_survives_context_return(self):
        process = self.child("import gpu_lock; lock=gpu_lock.acquire().retain_until_process_exit(); lock.close(); print('retained'); sys.stdin.read(1)")
        try:
            self.assertEqual(process.stdout.readline().strip(), b"retained")
            with self.assertRaisesRegex(ValueError, "lock is busy"):
                gpu_lock.acquire()
        finally:
            process.communicate(input=b"x", timeout=3)
        with gpu_lock.acquire():
            pass

    def test_wrong_inherited_inode_and_existing_output_are_rejected(self):
        wrong = os.open(self.root / "wrong-lock", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            with gpu_lock.acquire() as held:
                with mock.patch.dict(os.environ, {gpu_lock.INHERITED_FD: str(wrong)}):
                    with self.assertRaisesRegex(ValueError, "same owned regular"):
                        gpu_lock.acquire()
                output = self.root / "existing-SYNTHETIC.json"
                output.write_text('{"SYNTHETIC":true}')
                with mock.patch.object(cli.subprocess, "Popen", side_effect=AssertionError("must not spawn")):
                    with self.assertRaisesRegex(ValueError, "already exists under"):
                        cli._supervise_locked(k.load_plan(), argparse.Namespace(output=output), held)
                self.assertEqual(output.read_text(), '{"SYNTHETIC":true}')
        finally:
            os.close(wrong)

    def test_timeout_kills_process_group_and_retains_checkpoint(self):
        grandchild = "import sys,time;sys.path.insert(0,sys.argv[1]);import gpu_lock;gpu_lock.acquire().retain_until_process_exit();print('locked',flush=True);time.sleep(10)"
        body = ("import subprocess,time; p=subprocess.Popen([sys.executable,'-u','-c'," + repr(grandchild)
                + ",sys.argv[1]],stdout=subprocess.PIPE); p.stdout.readline(); print('group_ready'); time.sleep(10)")
        process = self.child(body)
        self.assertEqual(process.stdout.readline().strip(), b"group_ready")
        code, stdout, stderr, timed_out = cli.collect_child(process, .05)
        self.assertTrue(timed_out)
        self.assertEqual(code, 1)
        self.assertIsNotNone(process.poll())
        limit = time.monotonic() + 1
        while True:
            try:
                held = gpu_lock.acquire()
                held.close()
                break
            except ValueError:
                if time.monotonic() >= limit:
                    raise
                time.sleep(.01)
        output = self.root / "checkpoint-SYNTHETIC.json"
        output.write_text(json.dumps(dict(status="running", candidate_call_count=5,
                                          fixtures=[dict(fixture="SYNTHETIC", passes=[dict(passed=False)])])))
        cli.mark_timeout(output, 256, 6500)
        record = json.loads(output.read_bytes())
        self.assertEqual(record["candidate_call_count"], 5)
        self.assertEqual(record["fixtures"][0]["fixture"], "SYNTHETIC")
        self.assertEqual(record["status"], "unit_timeout")
        self.assertIn("unconfirmed beyond", record["runtime_execution_status"])
        self.assertEqual(cli.supervisor_timeout(k.load_plan()), 330)

    def test_atomic_checkpoint_fsyncs_parent_directory(self):
        original = os.fsync
        directory_syncs = []
        def sync(fd):
            directory_syncs.append(stat.S_ISDIR(os.fstat(fd).st_mode))
            return original(fd)
        with mock.patch.object(cli.os, "fsync", side_effect=sync):
            cli.atomic(self.root / "atomic-SYNTHETIC.json", b"{}\n")
        self.assertIn(True, directory_syncs)
        self.assertIn(False, directory_syncs)

    def test_supervisor_term_hup_int_clean_group_and_preserve_record(self):
        for signum in cli.SUPERVISOR_SIGNALS:
            with self.subTest(signal=signal.Signals(signum).name):
                output = self.root / (str(signum) + "-SYNTHETIC.json")
                ready = self.root / (str(signum) + "-ready")
                grandchild = ("import sys,time;sys.path.insert(0,sys.argv[1]);import gpu_lock;"
                              "gpu_lock.acquire().retain_until_process_exit();print('locked',flush=True);time.sleep(10)")
                worker = ("import sys,os,subprocess,time;from pathlib import Path;sys.path.insert(0,sys.argv[1]);import gpu_lock;"
                          "gpu_lock.acquire().retain_until_process_exit();"
                          "p=subprocess.Popen([sys.executable,'-u','-c'," + repr(grandchild) + ",sys.argv[1]],stdout=subprocess.PIPE,"
                          "pass_fds=(int(os.environ[gpu_lock.INHERITED_FD]),),close_fds=True);p.stdout.readline();"
                          "Path(sys.argv[2]).write_text('CPU-only ready');time.sleep(10)")
                parent = '''import json,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import cli,gpu_lock
out,ready=Path(sys.argv[2]),Path(sys.argv[3])
cli.atomic(out,cli.k.canonical(dict(status='running',synthetic_fixture=True,supervisor_closed=False,candidate_call_count=5,fixtures=[dict(fixture='SYNTHETIC')]))+b'\\n')
def ended(kind,signum):
    cli.mark_interrupted(out,256,6500,signum) if kind=='interrupted' else cli.mark_timeout(out,256,6500)
with gpu_lock.acquire() as held:
    code,stdout,stderr=cli.run_supervised_process([sys.executable,'-u','-c',WORKER,sys.argv[1],str(ready)],10,environment=held.child_environment(),pass_fds=(held.fd,),on_termination=ended)
    cli.close_supervisor_record(out,code)
raise SystemExit(code)
'''.replace("WORKER", repr(worker))
                process = subprocess.Popen([sys.executable, "-u", "-c", parent, str(k.HERE), str(output), str(ready)],
                                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=dict(os.environ), start_new_session=True)
                try:
                    until = time.monotonic() + 3
                    while not ready.exists() and process.poll() is None and time.monotonic() < until:
                        time.sleep(.01)
                    self.assertTrue(ready.exists(), "CPU worker did not reach its private signal fixture")
                    os.kill(process.pid, signum)
                    stdout, stderr = process.communicate(timeout=3)
                    self.assertEqual(process.returncode, 128 + signum, stderr.decode())
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.communicate()
                record = json.loads(output.read_bytes())
                self.assertEqual(record["status"], "unit_interrupted")
                self.assertEqual(record["supervisor_signal"], signal.Signals(signum).name)
                self.assertEqual(record["candidate_call_count"], 5)
                self.assertEqual(record["fixtures"], [dict(fixture="SYNTHETIC")])
                self.assertTrue(record["supervisor_closed"])
                self.assertFalse(record["gate_passed"])
                self.assertIn("unconfirmed beyond", record["runtime_execution_status"])
                with gpu_lock.acquire():
                    pass

    def test_supervisor_handlers_restore_after_scope(self):
        before = {signum: signal.getsignal(signum) for signum in cli.SUPERVISOR_SIGNALS}
        with self.assertRaises(cli.SupervisorInterrupted):
            with cli.supervisor_handlers():
                raise cli.SupervisorInterrupted(signal.SIGHUP)
        self.assertEqual(before, {signum: signal.getsignal(signum) for signum in cli.SUPERVISOR_SIGNALS})

    def test_pending_term_during_spawn_waits_for_child_handle(self):
        output, pidfile = self.root / "startup-SYNTHETIC.json", self.root / "startup-child-pid"
        parent = '''import os,signal,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import cli,gpu_lock
out,pidfile=Path(sys.argv[2]),Path(sys.argv[3])
cli.atomic(out,cli.k.canonical(dict(status='running',synthetic_fixture=True,supervisor_closed=False,candidate_call_count=7))+b'\\n')
real_popen=cli.subprocess.Popen
def spawn(*args,**kwargs):
    process=real_popen(*args,**kwargs)
    pidfile.write_text(str(process.pid))
    os.kill(os.getpid(),signal.SIGTERM)
    return process
cli.subprocess.Popen=spawn
def ended(kind,signum):
    cli.mark_interrupted(out,256,6500,signum)
with gpu_lock.acquire() as held:
    code,stdout,stderr=cli.run_supervised_process([sys.executable,'-c','import time;time.sleep(10)'],10,environment=held.child_environment(),pass_fds=(held.fd,),on_termination=ended)
    cli.close_supervisor_record(out,code)
raise SystemExit(code)
'''
        process = subprocess.Popen([sys.executable, "-u", "-c", parent, str(k.HERE), str(output), str(pidfile)],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=dict(os.environ), start_new_session=True)
        try:
            stdout, stderr = process.communicate(timeout=3)
            self.assertEqual(process.returncode, 128 + signal.SIGTERM, stderr.decode())
            record = json.loads(output.read_bytes())
            self.assertEqual(record["status"], "unit_interrupted")
            self.assertEqual(record["candidate_call_count"], 7)
            self.assertTrue(record["supervisor_closed"])
            with gpu_lock.acquire():
                pass
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()
            if pidfile.exists():
                try:
                    os.killpg(int(pidfile.read_text()), signal.SIGKILL)
                except ProcessLookupError:
                    pass


class LinuxWorkerGuardMockCPU(unittest.TestCase):
    """Mocks the libc operation; no actual Linux prctl or runtime import is executed."""
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="current-vllm-parent-guard-SYNTHETIC-")
        self.addCleanup(self.temp.cleanup)
        self.env = mock.patch.dict(os.environ, {"TMPDIR": self.temp.name}, clear=False)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.previous_fd = os.environ.pop(gpu_lock.INHERITED_FD, None)
        self.addCleanup(self.restore_fd)
        self.held = gpu_lock.acquire()
        self.addCleanup(self.held.close)
        self.supervised = mock.patch.dict(os.environ, {gpu_lock.INHERITED_FD: str(self.held.fd), gpu_lock.SUPERVISOR_PID: "12345"})
        self.supervised.start()
        self.addCleanup(self.supervised.stop)
        self.state = mock.patch.multiple(gpu_lock, _GUARDED_PID=None, _SUPERVISOR_PID=None)
        self.state.start()
        self.addCleanup(self.state.stop)

    def restore_fd(self):
        os.environ.pop(gpu_lock.INHERITED_FD, None)
        if self.previous_fd is not None:
            os.environ[gpu_lock.INHERITED_FD] = self.previous_fd

    def test_linux_prctl_is_armed_and_rechecked_before_imports(self):
        library = mock.Mock()
        library.prctl.return_value = 0
        with mock.patch.object(gpu_lock.sys, "platform", "linux"), \
             mock.patch.object(gpu_lock.os, "getppid", return_value=12345), \
             mock.patch.object(gpu_lock, "_is_qualify_supervisor", return_value=True), \
             mock.patch.object(gpu_lock.signal, "pthread_sigmask"), \
             mock.patch.object(gpu_lock.ctypes, "CDLL", return_value=library):
            gpu_lock.establish_supervised_worker()
            gpu_lock.assert_supervised_worker()
        library.prctl.assert_called_once_with(1, signal.SIGKILL, 0, 0, 0)
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("triton", sys.modules)

    def test_parent_exit_race_and_failed_prctl_are_refused(self):
        library = mock.Mock()
        library.prctl.return_value = 0
        with mock.patch.object(gpu_lock.sys, "platform", "linux"), \
             mock.patch.object(gpu_lock.os, "getppid", side_effect=[12345, 1]), \
             mock.patch.object(gpu_lock, "_is_qualify_supervisor", return_value=True), \
             mock.patch.object(gpu_lock.signal, "pthread_sigmask"), \
             mock.patch.object(gpu_lock.ctypes, "CDLL", return_value=library):
            with self.assertRaisesRegex(ValueError, "exited while"):
                gpu_lock.establish_supervised_worker()
        self.assertIsNone(gpu_lock._GUARDED_PID)
        library.prctl.return_value = -1
        with mock.patch.object(gpu_lock.sys, "platform", "linux"), \
             mock.patch.object(gpu_lock.os, "getppid", return_value=12345), \
             mock.patch.object(gpu_lock, "_is_qualify_supervisor", return_value=True), \
             mock.patch.object(gpu_lock.signal, "pthread_sigmask"), \
             mock.patch.object(gpu_lock.ctypes, "CDLL", return_value=library), \
             mock.patch.object(gpu_lock.ctypes, "get_errno", return_value=1):
            with self.assertRaises(OSError):
                gpu_lock.establish_supervised_worker()

    def test_manual_worker_or_missing_inherited_lock_is_refused(self):
        with mock.patch.dict(os.environ, {gpu_lock.SUPERVISOR_PID: ""}):
            with self.assertRaisesRegex(ValueError, "explicit supervisor PID"):
                gpu_lock.establish_supervised_worker()
        with mock.patch.dict(os.environ, {gpu_lock.INHERITED_FD: ""}):
            with self.assertRaisesRegex(ValueError, "inherited host-lock descriptor"):
                gpu_lock.establish_supervised_worker()
        with mock.patch.object(gpu_lock.sys, "platform", "linux"), \
             mock.patch.object(gpu_lock.os, "getppid", return_value=12345), \
             mock.patch.object(gpu_lock, "_is_qualify_supervisor", return_value=False), \
             mock.patch.object(gpu_lock.ctypes, "CDLL") as load:
            with self.assertRaisesRegex(ValueError, "public cli.py qualify"):
                gpu_lock.establish_supervised_worker()
            load.assert_not_called()


@unittest.skipUnless(os.environ.get("CURRENT_VLLM_UPSTREAM_TEST_ROOT"), "optional already-local pinned upstream checkout")
class OfficialHelperTransformationCPU(unittest.TestCase):
    def test_clean_full_helper_and_forbidden_source_changes_on_private_copy(self):
        original = Path(os.environ["CURRENT_VLLM_UPSTREAM_TEST_ROOT"]).resolve()
        plan = k.load_plan()
        self.assertEqual(k.upstream_sources(plan, original)["helper_mode"], "clean")
        with tempfile.TemporaryDirectory(prefix="current-vllm-official-helper-CPU-") as temporary:
            source = Path(temporary).resolve() / "private-upstream-copy"
            shutil.copytree(original, source, symlinks=True)
            helper = k.git(original, "cat-file", "blob", k.UPSTREAM + ":tools/use_existing_torch.py")
            path = Path(temporary) / "pinned-official-helper.py"
            path.write_bytes(helper)
            subprocess.run([sys.executable, str(path)], cwd=source, check=True, capture_output=True, timeout=30,
                           env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"})
            transformed = k.upstream_sources(plan, source)
            self.assertEqual(transformed["helper_mode"], "default_helper")
            self.assertTrue(transformed["helper_changed_files"])
            name = transformed["helper_changed_files"][0]
            transformed_bytes = (source / name).read_bytes()
            (source / name).write_bytes(k.git(source, "cat-file", "blob", k.UPSTREAM + ":" + name))
            with self.assertRaisesRegex(ValueError, "Partial dependency-helper"):
                k.upstream_sources(plan, source)
            (source / name).write_bytes(transformed_bytes + b"\nUNREGISTERED_DEPENDENCY==999\n")
            with self.assertRaisesRegex(ValueError, "outside the exact official"):
                k.upstream_sources(plan, source)
            (source / name).write_bytes(transformed_bytes)
            other = source / ".gitignore"
            unchanged = other.read_bytes()
            other.write_bytes(unchanged + b"\n# SYNTHETIC unrelated tracked change\n")
            with self.assertRaisesRegex(ValueError, "outside the exact official"):
                k.upstream_sources(plan, source)
            other.write_bytes(unchanged)
            extra = source / "UNREGISTERED_SOURCE.py"
            extra.write_text("# SYNTHETIC untracked source\n")
            with self.assertRaisesRegex(ValueError, "Nonignored untracked"):
                k.upstream_sources(plan, source)
            exclude = source / ".git/info/exclude"
            exclude.write_text(exclude.read_text() + "\n/UNREGISTERED_SOURCE.py\n/build/\n")
            with self.assertRaisesRegex(ValueError, "Ignored untracked source"):
                k.upstream_sources(plan, source)
            extra.unlink()
            build_output = source / "build/CMakeCache.txt"
            build_output.parent.mkdir()
            build_output.write_text("SYNTHETIC ignored build metadata, no build performed\n")
            self.assertEqual(k.upstream_sources(plan, source)["helper_mode"], "default_helper")
        self.assertEqual(k.git(original, "status", "--porcelain").strip(), b"")


if __name__ == "__main__":
    unittest.main(verbosity=2)
