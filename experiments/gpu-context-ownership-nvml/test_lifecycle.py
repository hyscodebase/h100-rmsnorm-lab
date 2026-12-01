"""CPU-only process/lock fixtures; no NVML, Torch, CUDA, SSH, or scientific exports."""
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
import gpu_lock
import protocol as k

HERE = Path(__file__).resolve().parent


class AdmissionCPU(unittest.TestCase):
    def test_false_guard_precedes_host_lock_preparation_and_runtime(self):
        plan = copy.deepcopy(k.load_plan());plan['registered'] = False
        with mock.patch.object(gpu_lock,'acquire',side_effect=AssertionError('No lock')), \
             mock.patch.object(gpu_lock,'establish_supervised_worker',side_effect=AssertionError('No worker')), \
             mock.patch.object(k,'prepare',side_effect=AssertionError('No preparation')):
            for entry in (cli.supervise,cli.qualify):
                with self.subTest(entry=entry.__name__),self.assertRaisesRegex(ValueError,'registered=false'):
                    entry(plan,argparse.Namespace())
        self.assertNotIn('torch',sys.modules)

    def test_failed_cpu_source_gate_precedes_output_and_observer_import(self):
        plan = copy.deepcopy(k.load_plan())
        original = builtins.__import__
        def guarded(name,*args,**kwargs):
            if name.split('.')[0] in ('runtime','torch','triton','nvml_observer'):
                raise AssertionError('Source gate must precede observer/runtime import')
            return original(name,*args,**kwargs)
        with tempfile.TemporaryDirectory(prefix='owner-gate-CPU-') as temporary:
            output = Path(temporary)/'not-created.json'
            with mock.patch.object(k,'require_registered'),mock.patch.object(gpu_lock,'establish_supervised_worker'), \
                 mock.patch.object(gpu_lock,'acquire'),mock.patch.object(k,'prepare',side_effect=ValueError('CPU fixture pin rejected')), \
                 mock.patch('builtins.__import__',side_effect=guarded):
                with self.assertRaisesRegex(ValueError,'pin rejected'):
                    cli.qualify(plan,argparse.Namespace(output=output,source_pin=Path(temporary)/'PIN.json'))
            self.assertFalse(output.exists())

    def test_inconclusive_is_terminal_without_erasing_partial_contexts(self):
        record = dict(status='inconclusive',gate_passed=False,inconclusive_reason='CPU-only unavailable PID mapping',
                      contexts=[{'CPU_ONLY_PARTIAL':True}])
        saved = copy.deepcopy(record)
        self.assertEqual(cli.runtime_outcome_code(record),3);self.assertEqual(saved,record)
        for change in ({'gate_passed':True},{'inconclusive_reason':''},{'status':'running'}):
            with self.subTest(change=change),self.assertRaises(ValueError):cli.runtime_outcome_code({**record,**change})

    def test_linux_subreaper_setup_is_checked(self):
        libc = mock.Mock();libc.prctl.return_value = 0
        with mock.patch.object(cli.sys,'platform','linux'),mock.patch.object(cli.ctypes,'CDLL',return_value=libc):
            self.assertTrue(cli.enable_subreaper())
        libc.prctl.assert_called_once_with(36,1,0,0,0)
        libc.prctl.return_value = -1
        with mock.patch.object(cli.sys,'platform','linux'),mock.patch.object(cli.ctypes,'CDLL',return_value=libc), \
             mock.patch.object(cli.ctypes,'get_errno',return_value=1),self.assertRaises(OSError):cli.enable_subreaper()


class PrivateLifecycleCPU(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='owner-lock-CPU-');self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.env = mock.patch.dict(os.environ,{'TMPDIR':str(self.root),'PYTHONDONTWRITEBYTECODE':'1'},clear=False)
        self.env.start();self.addCleanup(self.env.stop)
        self.old_fd = os.environ.pop(gpu_lock.INHERITED_FD,None);self.addCleanup(self.restore_fd)

    def restore_fd(self):
        os.environ.pop(gpu_lock.INHERITED_FD,None)
        if self.old_fd is not None:os.environ[gpu_lock.INHERITED_FD] = self.old_fd

    def command(self,body,*extra):
        return [sys.executable,'-u','-c','import sys;sys.path.insert(0,sys.argv[1]);'+body,str(HERE),*map(str,extra)]

    def test_shared_lock_collision_and_inherited_lifetime(self):
        with gpu_lock.acquire() as held:
            denied = subprocess.run(self.command('import gpu_lock;gpu_lock.acquire()'),capture_output=True,timeout=3)
            self.assertNotEqual(denied.returncode,0);self.assertIn(b'lock is busy',denied.stderr)
            process = subprocess.Popen(self.command("import gpu_lock;gpu_lock.acquire().retain_until_process_exit();print('held');sys.stdin.read(1)"),
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=held.child_environment(),pass_fds=(held.fd,),close_fds=True)
            try:
                self.assertEqual(process.stdout.readline().strip(),b'held');held.close()
                with self.assertRaisesRegex(ValueError,'lock is busy'):gpu_lock.acquire()
            finally:process.communicate(input=b'x',timeout=3)
        with gpu_lock.acquire():pass

    def test_existing_output_is_refused_under_lock_without_spawn(self):
        output = self.root/'existing.json';output.write_text('{"CPU_ONLY":true}')
        with gpu_lock.acquire() as held,mock.patch.object(cli,'enable_subreaper',side_effect=AssertionError('No spawn')):
            with self.assertRaisesRegex(ValueError,'already exists'):
                cli._supervise_locked(k.load_plan(),argparse.Namespace(output=output),held)
        self.assertEqual(output.read_text(),'{"CPU_ONLY":true}')

    def test_atomic_receipt_syncs_file_and_directory(self):
        real = os.fsync;types = []
        def sync(fd):types.append(stat.S_ISDIR(os.fstat(fd).st_mode));return real(fd)
        with mock.patch.object(cli.os,'fsync',side_effect=sync):cli.atomic(self.root/'receipt.json',b'{}\n')
        self.assertIn(True,types);self.assertIn(False,types)

    def test_group_timeout_kills_cpu_descendants_before_lock_release(self):
        grandchild = "import time,gpu_lock;gpu_lock.acquire().retain_until_process_exit();time.sleep(10)"
        observer = "import os,subprocess,time,gpu_lock;p=subprocess.Popen("+repr(self.command(grandchild))+",pass_fds=(int(os.environ[gpu_lock.INHERITED_FD]),),close_fds=True);time.sleep(10)"
        with gpu_lock.acquire() as held:
            code,out,err,cleanup = cli.run_supervised_process(self.command(observer),.2,
                environment=held.child_environment(),pass_fds=(held.fd,),cleanup_grace=3)
            self.assertEqual(code,1);self.assertTrue(cleanup['timed_out']);self.assertTrue(cleanup['group_empty'])
        with gpu_lock.acquire():pass

    def test_signal_handlers_restore(self):
        before = {n:signal.getsignal(n) for n in cli.SUPERVISOR_SIGNALS}
        with self.assertRaises(cli.SupervisorInterrupted):
            with cli.supervisor_handlers():raise cli.SupervisorInterrupted(signal.SIGHUP)
        self.assertEqual(before,{n:signal.getsignal(n) for n in cli.SUPERVISOR_SIGNALS})

    def test_term_hup_int_clean_cpu_group_before_global_lock_release(self):
        for number in cli.SUPERVISOR_SIGNALS:
            with self.subTest(signal=number):
                ready,result = self.root/(str(number)+'-ready'),self.root/(str(number)+'-result.json')
                child = self.command("import os,json,time;from pathlib import Path;Path(sys.argv[2]).write_text(json.dumps({'pgid':os.getpgrp()}));time.sleep(10)",ready)
                body = ("import json,gpu_lock,cli;from pathlib import Path;"
                    "held=gpu_lock.acquire();"
                    "code,out,err,cleanup=cli.run_supervised_process("+repr(child)+",10,environment=held.child_environment(),pass_fds=(held.fd,),cleanup_grace=3);"
                    "Path(sys.argv[2]).write_text(json.dumps({'code':code,'cleanup':cleanup}));held.close();raise SystemExit(code)")
                parent = subprocess.Popen(self.command(body,result),stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                                          env=dict(os.environ),start_new_session=True)
                try:
                    until = time.monotonic()+3
                    while not ready.exists() and parent.poll() is None and time.monotonic()<until:time.sleep(.01)
                    self.assertTrue(ready.exists(),'CPU child did not reach signal barrier')
                    os.kill(parent.pid,number);out,err=parent.communicate(timeout=4)
                    self.assertEqual(parent.returncode,128+number,err.decode())
                    receipt=json.loads(result.read_bytes());self.assertTrue(receipt['cleanup']['group_empty'])
                    self.assertEqual(receipt['cleanup']['supervisor_signal'],signal.Signals(number).name)
                finally:
                    if parent.poll() is None:parent.kill();parent.communicate(timeout=3)
                    if ready.exists():
                        try:os.killpg(json.loads(ready.read_bytes())['pgid'],signal.SIGKILL)
                        except ProcessLookupError:pass
                with gpu_lock.acquire():pass

    def test_public_closure_preserves_partial_checkpoint_on_timeout(self):
        output = self.root/'partial.json';record = dict(status='running',contexts=[{'CPU_ONLY_PARTIAL':True}],gate_passed=False)
        cleanup = dict(group_empty=True,adopted_children_reaped=[],descendants_present_after_observer_exit=False,
                       timed_out=True,supervisor_signal=None)
        def simulated(*args,**kwargs):cli.atomic(output,k.canonical(record));return 1,b'',b'',cleanup
        with gpu_lock.acquire() as held,mock.patch.object(cli,'enable_subreaper',return_value=False), \
             mock.patch.object(cli,'run_supervised_process',side_effect=simulated):
            code = cli._supervise_locked(k.load_plan(),argparse.Namespace(output=output,source_pin=self.root/'PIN.json'),held)
        final = json.loads(output.read_bytes());self.assertEqual(code,1)
        self.assertEqual(final['contexts'],record['contexts']);self.assertTrue(final['supervisor_closed'])
        self.assertEqual(final['status'],'unit_timeout');self.assertFalse(final['gate_passed'])

    @unittest.skipUnless(sys.platform == 'linux','Actual Linux adoption/reaping requires Linux; no GPU used')
    def test_linux_dead_observer_descendants_are_adopted_and_reaped(self):
        cli.enable_subreaper()
        child = self.command('import time;time.sleep(10)')
        observer = "import subprocess;p=subprocess.Popen("+repr(child)+",stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);print('CPU-only observer exits')"
        with gpu_lock.acquire() as held:
            code,out,err,cleanup = cli.run_supervised_process(self.command(observer),3,
                environment=held.child_environment(),pass_fds=(held.fd,),cleanup_grace=3)
        self.assertEqual(code,0);self.assertTrue(cleanup['group_empty'])
        self.assertTrue(cleanup['adopted_children_reaped']);self.assertTrue(cleanup['descendants_present_after_observer_exit'])


if __name__ == '__main__':unittest.main(verbosity=2)
