"""CPU-only lifecycle tests; private lock/checkpoint fixtures, no runtime imports."""
import argparse
import builtins
import copy
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import cli
import protocol as k
import gpu_lock

HERE = Path(__file__).resolve().parent

class DisabledPipelineCPU(unittest.TestCase):
    def test_energy_inconclusive_is_distinct_closed_outcome_without_erasing_observations(self):
        record = dict(status="energy_inconclusive", gate_passed=False,
                      inconclusive_reason="CPU-only fabricated counter failure",
                      periods=[{"CPU_ONLY_SYNTHETIC": True}], compiled_artifacts={"retained": "metadata"})
        original = copy.deepcopy(record)
        self.assertEqual(cli.runtime_outcome_code(record, "timing"), 3)
        self.assertEqual(record, original)
        for change in ({"gate_passed": True}, {"inconclusive_reason": ""}, {"status": "runtime_rejection"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                cli.runtime_outcome_code({**record, **change}, "timing")

    def test_original_pipeline_seeds_cannot_enter_new_unit_grid(self):
        plan = copy.deepcopy(k.load_plan())
        for args in (argparse.Namespace(mode="pilot", pool=None, seed=6600, timing_pin=None),
                     argparse.Namespace(mode="timing", pool=1, seed=6601, timing_pin=None)):
            with self.subTest(seed=args.seed), self.assertRaises(ValueError):
                cli.unit_args(plan, args)
        for pool in (64, 1152):
            with self.subTest(pool=pool), self.assertRaises(ValueError):
                cli.unit_args(plan, argparse.Namespace(mode="timing", pool=pool, seed=7301, timing_pin=None))

    def test_false_guard_precedes_lock_and_runtime(self):
        plan = copy.deepcopy(k.load_plan())
        plan["registered"] = False
        with mock.patch.object(gpu_lock, "acquire", side_effect=AssertionError("Must not lock")), mock.patch.object(k, "prepare", side_effect=AssertionError("Must not prepare")):
            with self.assertRaisesRegex(ValueError, "registered=false"):
                cli.supervise(plan, argparse.Namespace())
            with self.assertRaisesRegex(ValueError, "registered=false"):
                cli.qualify(plan, argparse.Namespace())
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("triton", sys.modules)

    def test_cpu_prepare_failure_precedes_output_and_runtime_import(self):
        plan = copy.deepcopy(k.load_plan())
        plan.update(registered=True, maximum_unit_seconds=900, cleanup_grace_seconds=30)
        previous_runtime = sys.modules.get("runtime")
        original_import = builtins.__import__
        def guarded_import(name, *args, **kwargs):
            if name in ("runtime", "torch", "triton"):
                raise AssertionError("CPU prepare failure must precede runtime imports")
            return original_import(name, *args, **kwargs)
        with tempfile.TemporaryDirectory(prefix="pipeline-prepare-failure-CPU-") as temporary:
            output = Path(temporary) / "never-created.json"
            args = argparse.Namespace(mode="pilot", pool=None, seed=7300, timing_pin=None, output=output)
            with mock.patch.object(k, "require_registered"), \
                 mock.patch.object(k, "prepare", side_effect=ValueError("CPU-only synthetic source failure")), \
                 mock.patch.object(gpu_lock, "establish_supervised_worker"), \
                 mock.patch.object(gpu_lock, "acquire"), mock.patch.object(builtins, "__import__", side_effect=guarded_import):
                with self.assertRaisesRegex(ValueError, "synthetic source failure"):
                    cli.qualify(plan, args)
            self.assertFalse(output.exists())
        self.assertIs(sys.modules.get("runtime"), previous_runtime)
        self.assertNotIn("torch", sys.modules)

class PrivateHostLockAndTimeout(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="current-vllm-lock-SYNTHETIC-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.environ = mock.patch.dict(os.environ, {"TMPDIR": str(self.root), "PYTHONDONTWRITEBYTECODE": "1"}, clear=False)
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
        return subprocess.Popen([sys.executable, "-u", "-c", script, str(HERE)],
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
        cli.mark_timeout(output, "timing", 1, 7301)
        record = json.loads(output.read_bytes())
        self.assertEqual(record["candidate_call_count"], 5)
        self.assertEqual(record["fixtures"][0]["fixture"], "SYNTHETIC")
        self.assertEqual(record["status"], "unit_timeout")
        self.assertIs(record["performance_collection"], True)
        self.assertIn("unconfirmed beyond", record["runtime_execution_status"])
        self.assertEqual(cli.supervisor_timeout(dict(maximum_unit_seconds=900, cleanup_grace_seconds=30)), 930)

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
    cli.mark_interrupted(out,"timing",1,7301,signum) if kind=='interrupted' else cli.mark_timeout(out,256,6500)
with gpu_lock.acquire() as held:
    code,stdout,stderr=cli.run_supervised_process([sys.executable,'-u','-c',WORKER,sys.argv[1],str(ready)],10,environment=held.child_environment(),pass_fds=(held.fd,),on_termination=ended)
    cli.close_supervisor_record(out,code)
raise SystemExit(code)
'''.replace("WORKER", repr(worker))
                process = subprocess.Popen([sys.executable, "-u", "-c", parent, str(HERE), str(output), str(ready)],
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
    cli.mark_interrupted(out,"timing",1,7301,signum)
with gpu_lock.acquire() as held:
    code,stdout,stderr=cli.run_supervised_process([sys.executable,'-c','import time;time.sleep(10)'],10,environment=held.child_environment(),pass_fds=(held.fd,),on_termination=ended)
    cli.close_supervisor_record(out,code)
raise SystemExit(code)
'''
        process = subprocess.Popen([sys.executable, "-u", "-c", parent, str(HERE), str(output), str(pidfile)],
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

if __name__ == "__main__":
    unittest.main(verbosity=2)
