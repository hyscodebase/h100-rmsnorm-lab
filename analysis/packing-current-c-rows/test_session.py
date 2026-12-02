"""Fake/proc ownership tests: no SSH, real signal, GPU or running-job change."""
import ast,contextlib,io,json
from pathlib import Path
import signal,tempfile,unittest
from unittest.mock import patch
SOURCE=Path(__file__).with_name('session.py')
TREE=ast.parse(SOURCE.read_text())
CODE=next(n.value.value for n in ast.walk(TREE) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='code' for t in n.targets))
SCRIPT='/root/Data/h100-vllm034-cu126/lab/experiments/packing-current-c-rows/cli.py'
OUTPUT='/owned/current/record.json'

class StopOwnership(unittest.TestCase):
    def execute(self,root,commands,closed=False):
        proc=root/'proc';proc.mkdir();output=root/'record.json';output.write_text(json.dumps({'supervisor_closed':closed,'status':'measured' if closed else 'running'}))
        for pid,argv in commands.items():
            folder=proc/str(pid);folder.mkdir();(folder/'cmdline').write_bytes(b'\0'.join(a.encode() for a in argv)+b'\0')
        def mapped(*parts):
            if parts[0]=='/proc':return proc.joinpath(*parts[1:])
            if parts==(OUTPUT,):return output
            raise AssertionError('Unexpected path outside the fake fixture')
        calls=[]
        def fake_kill(pid,sig):
            calls.append((pid,sig));(proc/str(pid)/'cmdline').unlink();(proc/str(pid)).rmdir()
            output.write_text(json.dumps({'supervisor_closed':True,'status':'unit_interrupted','supervisor_signal':15}))
        out=io.StringIO()
        with patch('pathlib.Path',side_effect=mapped),patch('os.kill',side_effect=fake_kill) as kill,patch('sys.argv',['remote',OUTPUT]),contextlib.redirect_stdout(out):
            try:exec(CODE,{'__name__':'cpu_fake_proc_fixture'})
            except RuntimeError:
                kill.assert_not_called();raise
        return json.loads(out.getvalue()),calls
    def test_only_matching_public_supervisor_is_signaled(self):
        with tempfile.TemporaryDirectory() as directory:
            result,calls=self.execute(Path(directory),{123:['python',SCRIPT,'qualify','--output',OUTPUT],456:['python',SCRIPT,'_worker','--output',OUTPUT],789:['python',SCRIPT,'qualify','--output','/different/record.json']})
        self.assertEqual(calls,[(123,signal.SIGTERM)])
        self.assertTrue(result['supervisor_absent']);self.assertTrue(result['closed'])
    def test_ambiguous_public_ownership_refuses_all_signals(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError,'Ambiguous public supervisor'):
                self.execute(Path(directory),{123:['python',SCRIPT,'qualify','--output',OUTPUT],124:['python',SCRIPT,'qualify','--output',OUTPUT]})
    def test_already_closed_record_without_owner_needs_no_signal(self):
        with tempfile.TemporaryDirectory() as directory:
            result,calls=self.execute(Path(directory),{456:['python',SCRIPT,'_worker','--output',OUTPUT]},closed=True)
        self.assertEqual(calls,[]);self.assertTrue(result['closed']);self.assertTrue(result['supervisor_absent'])

if __name__=='__main__':unittest.main()
