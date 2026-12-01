"""CPU-only fabricated lifecycle/XML/ctypes tests. No Torch, NVML or GPU execution."""
import copy
import ctypes as C
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import cuda_child as child
import nvml_observer as nv
import runtime as r


def xml(rows=(),uuid=r.GPU_UUID,driver=r.DRIVER):
    data=''.join('<process_info><pid>%s</pid><type>%s</type><process_name>%s</process_name><used_memory>%s</used_memory></process_info>'%row for row in rows)
    return ('<nvidia_smi_log><driver_version>'+driver+'</driver_version><gpu><uuid>'+uuid+'</uuid><processes>'+data+'</processes></gpu></nvidia_smi_log>').encode()


def sample(pid=42,allocation=24*r.GIB,stamp=1_000_000_000,empty=False):
    return dict(status='valid',perf_counter_ns=stamp,query_start_ns=stamp,query_end_ns=stamp+1,
        gpu_uuid=r.GPU_UUID,driver=r.DRIVER,processes=[] if empty else [dict(pid=pid,type='C',process_name='python',used_gpu_memory_bytes=allocation+r.GIB)],
        resource=dict(memory_used_bytes=1000 if empty else allocation+r.GIB,memory_free_bytes=84*r.GIB))


class RuntimeCPU(unittest.TestCase):
    def test_false_prepared_refuses_before_observer_or_cuda_import(self):
        def reject(*args):raise ValueError('unprepared')
        with mock.patch.object(r.k,'require_prepared',side_effect=reject), \
             mock.patch.object(nv,'Observer',side_effect=AssertionError('must not query NVML')):
            with self.assertRaisesRegex(ValueError,'unprepared'):
                r.run_prepared({},object(),SimpleNamespace(),{},lambda:None)

    def test_shared_lock_guard_precedes_observer_construction(self):
        with mock.patch.object(r.k,'require_prepared',return_value={}), \
             mock.patch.object(r.gpu_lock,'assert_supervised_worker',side_effect=ValueError('unsupervised')), \
             mock.patch.object(nv,'Observer',side_effect=AssertionError('must not query NVML')):
            with self.assertRaisesRegex(ValueError,'unsupervised'):
                r.run_prepared({},object(),SimpleNamespace(),{},lambda:None)

    def test_xml_preserves_type_pid_memory_and_refuses_ambiguous_identity(self):
        row=nv.parse_inventory(xml([(77,'C','python','24576 MiB')]),r.GPU_UUID,r.DRIVER)[0]
        self.assertEqual(row,dict(pid=77,type='C',process_name='python',used_gpu_memory_bytes=24*r.GIB))
        self.assertEqual(nv.parse_inventory(xml(),r.GPU_UUID,r.DRIVER),[])
        for data in (xml(uuid='GPU-other'),xml(driver='other'),xml([(77,'C','python','N/A')]),xml([(77,'C','python','1 MiB'),(77,'C','python','1 MiB')])):
            with self.assertRaises(ValueError):nv.parse_inventory(data,r.GPU_UUID,r.DRIVER)

    def test_inventory_unknown_mps_graphics_extra_and_memory_bounds_fail_closed(self):
        base=sample();self.assertEqual(nv.require_inventory(base,allocation_bytes=24*r.GIB),(42,'python'))
        cases=[]
        for field,value in [('type','G'),('type','M'),('type','M+C'),('type','C+G'),('process_name','nvidia-cuda-mps-server'),('used_gpu_memory_bytes',23*r.GIB),('used_gpu_memory_bytes',28*r.GIB)]:
            item=copy.deepcopy(base);item['processes'][0][field]=value;cases.append(item)
        cases += [dict(base,status='unavailable'),dict(base,processes=[]),dict(base,processes=base['processes']*2)]
        for item in cases:
            with self.assertRaises(ValueError):nv.require_inventory(item,allocation_bytes=24*r.GIB)
        with self.assertRaises(ValueError):nv.require_inventory(base,owner=(99,'python'),allocation_bytes=24*r.GIB)

    def test_actual_prior_empty_name_is_preserved_but_missing_element_refuses(self):
        previous=json.loads((r.k.ROOT/r.k.PARENT_CONTEXT_PATH).read_bytes())
        raw=previous['contexts'][0]['pre_samples'][0]['xml_query']['stdout']
        rows=nv.parse_inventory(raw,r.GPU_UUID,r.DRIVER)
        self.assertEqual(rows,[dict(pid=3420814,type='C',process_name='',used_gpu_memory_bytes=25252*(1<<20))])
        point=sample();point['processes']=rows
        self.assertEqual(nv.require_inventory(point,allocation_bytes=24*r.GIB),(3420814,''))
        import xml.etree.ElementTree as ET
        tree=ET.fromstring(raw);row=tree.find('gpu/processes/process_info');row.remove(row.find('process_name'))
        with self.assertRaises(ValueError):nv.parse_inventory(ET.tostring(tree),r.GPU_UUID,r.DRIVER)

    def test_graph_validator_checks64_kernels_and_one_serial_chain(self):
        nodes=list(range(1,65));edges=[[i,i+1] for i in range(1,64)]
        self.assertTrue(child.validate_graph(nodes,[0]*64,edges)['single_serial_chain'])
        self.assertTrue(child.validate_graph(nodes,[0]*64,edges[:-1]+[[64,1]])['single_serial_chain'])
        for n,t,e in [(nodes[:-1],[0]*63,edges),(nodes,[0]*63+[1],edges),(nodes,[0]*64,edges[:-1]+[[64,2]]),(nodes,[0]*64,edges[:-1]+[edges[0]])]:
            with self.assertRaises(ValueError):child.validate_graph(n,t,e)

    def test_graph_reader_uses_bounded_real_ctypes_call_signatures(self):
        ptr,size=C.c_void_p,C.c_size_t
        nodes_proto=C.CFUNCTYPE(C.c_int,ptr,C.POINTER(ptr),C.POINTER(size))
        type_proto=C.CFUNCTYPE(C.c_int,ptr,C.POINTER(C.c_int))
        edges_proto=C.CFUNCTYPE(C.c_int,ptr,C.POINTER(ptr),C.POINTER(ptr),C.POINTER(size))
        @nodes_proto
        def nodes(graph,out,count):
            count[0]=64
            if out:
                for i in range(64):out[i]=i+1
            return 0
        @type_proto
        def kind(node,out):out[0]=0;return 0
        @edges_proto
        def edges(graph,left,right,count):
            count[0]=63
            if left:
                for i in range(63):left[i]=i+1;right[i]=i+2
            return 0
        lib=SimpleNamespace(cudaGraphGetNodes=nodes,cudaGraphNodeGetType=kind,cudaGraphGetEdges=edges)
        got=child.graph_metadata(123,library=lib)
        self.assertEqual(got['graph_node_count'],64);self.assertEqual(got['edge_count'],63)
        self.assertEqual(len(got['api_calls']),68)

    def test_proc_identity_records_real_namespace_inode_and_start_ticks(self):
        with tempfile.TemporaryDirectory(prefix='context-owner-proc-CPU-') as temp:
            base=Path(temp)/'123';(base/'ns').mkdir(parents=True);(base/'ns/pid').write_bytes(b'CPU-only inode')
            (base/'status').write_text('Name:\tpython\nNSpid:\t999 123\n')
            fields=['S']+['0']*18+['7654']+['0']*5
            (base/'stat').write_text('123 (python with spaces) '+' '.join(fields))
            got=child.process_identity(123,nonce='a'*32,proc_root=Path(temp))
            self.assertEqual(got['nspid'],[999,123]);self.assertEqual(got['proc_starttime_ticks'],7654)
            self.assertEqual(got['pid_namespace_inode'],(base/'ns/pid').stat().st_ino)

    def test_child_nonce_guard_and_parent_death_race_precede_runtime_imports(self):
        lock=SimpleNamespace(INHERITED_FD='LOCK_FD',validate_fd=mock.Mock(),lock_path=lambda:Path('/private/tmp/CPU-only'),
            acquire=mock.Mock(),assert_retained_for_runtime=mock.Mock())
        env={child.PARENT_ENV:'123',child.NONCE_ENV:'a'*32,'LOCK_FD':'9'}
        prctl=mock.Mock(return_value=0)
        with mock.patch.dict(os.environ,env),mock.patch.object(child.sys,'platform','linux'), \
             mock.patch.object(child.os,'getppid',side_effect=[123,1]),mock.patch.object(child.os,'getpgid',return_value=123), \
             mock.patch.object(child.C,'CDLL',return_value=SimpleNamespace(prctl=prctl)):
            with self.assertRaisesRegex(ValueError,'Observer exited'):child.establish_child_guard('a'*32,gpu_lock=lock)
        lock.acquire.assert_not_called()
        with mock.patch.dict(os.environ,env),mock.patch.object(child.C,'CDLL',side_effect=AssertionError('must not load libc')):
            with self.assertRaises(ValueError):child.establish_child_guard('b'*32,gpu_lock=lock)

    def test_cleanup_always_kills_then_waits_finite_child(self):
        process=SimpleNamespace(poll=lambda:None,kill=mock.Mock(),wait=mock.Mock(return_value=-9))
        result=r.terminate_and_wait(process)
        process.kill.assert_called_once();process.wait.assert_called_once_with(timeout=10)
        self.assertEqual(result['returncode'],-9);self.assertTrue(result['waited'])

    def test_private_cuda_child_requires_actual_observer_and_public_ancestor(self):
        with tempfile.TemporaryDirectory(prefix='context-owner-ancestry-CPU-') as temp:
            root=Path(temp);base=root/'123';base.mkdir();(base/'cwd').symlink_to(HERE,target_is_directory=True)
            (base/'status').write_text('PPid:\t777\n')
            (base/'cmdline').write_bytes(b'python\0'+str(HERE/'cli.py').encode()+b'\0_worker\0')
            lock=SimpleNamespace(SUPERVISOR_PID='CPU_PUBLIC_PARENT',_is_qualify_supervisor=lambda pid:pid==777)
            with mock.patch.dict(os.environ,{'CPU_PUBLIC_PARENT':'777'}):
                child.validate_observer_ancestry(123,gpu_lock=lock,proc_root=root)
                (base/'cmdline').write_bytes(b'python\0not-an-observer.py\0')
                with self.assertRaisesRegex(ValueError,'source-pinned observer'):
                    child.validate_observer_ancestry(123,gpu_lock=lock,proc_root=root)
                lock._is_qualify_supervisor=lambda pid:False
                with self.assertRaisesRegex(ValueError,'public qualify ancestor'):
                    child.validate_observer_ancestry(123,gpu_lock=lock,proc_root=root)

    def test_context_ready_failure_still_kills_waits_and_closes_all_pipes(self):
        process=SimpleNamespace(pid=123,poll=lambda:None,kill=mock.Mock(),wait=mock.Mock(return_value=-9),
            stdin=io.BytesIO(),stdout=io.BytesIO(),stderr=io.BytesIO())
        channel=SimpleNamespace(next=lambda deadline:dict(kind='wrong'),poll=lambda timeout:None)
        context=dict(nonce='a'*32,allocation_bytes=24*r.GIB)
        with mock.patch.object(r,'_shared_fd',return_value=9),mock.patch.object(r,'Channel',return_value=channel), \
             mock.patch.object(child,'process_identity',return_value=dict(local_pid=123,nonce='a'*32)):
            with self.assertRaises(r.Inconclusive):r._context(None,SimpleNamespace(source_pin=Path('/private/tmp/CPU-only')),context,lambda:None,1000,spawn=lambda *a,**k:process)
        self.assertTrue(context['exit']['waited']);self.assertTrue(process.stdin.closed);process.kill.assert_called_once()

    def test_observer_source_and_fixed_child_work_do_not_load_norm_or_energy(self):
        source=Path(r.__file__).read_text();csource=Path(child.__file__).read_text()
        self.assertNotIn('import torch',source)
        self.assertNotIn('nvmlDeviceGetComputeRunningProcesses',Path(nv.__file__).read_text())
        self.assertNotIn('nvmlDeviceGetTotalEnergyConsumption',Path(nv.__file__).read_text())
        self.assertIn('for _ in range(64): graph.replay()',csource)
        self.assertIn('for _ in range(64): fill_kernel[(grid,)]',csource)
        self.assertIn('first = _fill_tl.program_id(0).to(_fill_tl.int64)',csource)
        self.assertIn('stride = _fill_tl.num_programs(0).to(_fill_tl.int64)',csource)


if __name__=='__main__':unittest.main()
