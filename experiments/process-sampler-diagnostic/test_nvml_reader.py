"""Synthetic ctypes ABI fixtures. No actual NVML library/device/process calls."""
import ctypes as C
import hashlib
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock
import nvml_reader as n


class Fn:
    def __init__(self,call):self.call=call
    def __call__(self,*args):return self.call(*args)


def library(*,power_status=0,handle_status=0):
    def handle(uuid,pointer):
        C.cast(pointer,C.POINTER(C.c_void_p)).contents.value=123
        return handle_status
    def util(handle,pointer):
        value=C.cast(pointer,C.POINTER(n.NvmlReader.Utilization)).contents;value.gpu=99;value.memory=93;return 0
    def memory(handle,pointer):
        value=C.cast(pointer,C.POINTER(n.NvmlReader.Memory)).contents;value.total=80<<30;value.used=73<<30;value.free=7<<30;return 0
    def scalar(value,status=0):
        def call(*args):C.cast(args[-1],C.POINTER(C.c_uint)).contents.value=value;return status
        return call
    return types.SimpleNamespace(nvmlInit_v2=Fn(lambda:0),nvmlShutdown=Fn(lambda:0),
        nvmlDeviceGetHandleByUUID=Fn(handle),nvmlDeviceGetUtilizationRates=Fn(util),nvmlDeviceGetMemoryInfo=Fn(memory),
        nvmlDeviceGetPowerUsage=Fn(scalar(400123,power_status)),nvmlDeviceGetTemperature=Fn(scalar(42)),nvmlDeviceGetClockInfo=Fn(scalar(1980)))


class ReaderCPU(unittest.TestCase):
    def test_nvml_mapping_metadata_uses_real_temporary_backing_file_without_library_load(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'libnvidia-ml.so.CPU_ONLY';path.write_bytes(b'CPU_ONLY_NOT_A_LIBRARY');info=path.stat()
            line=f'1000-2000 r--p 0000 {os.major(info.st_dev):x}:{os.minor(info.st_dev):x} {info.st_ino} {path}\n'
            with mock.patch.object(Path,'read_text',return_value=line),mock.patch.object(n.C,'CDLL',side_effect=AssertionError('No load')):
                result=n.mapped_nvml_library()
            self.assertEqual(result['status'],'recorded');item=result['libraries'][0]
            self.assertTrue(item['pathname_matches_maps_identity']);self.assertEqual(item['pathname_file_sha256'],hashlib.sha256(path.read_bytes()).hexdigest())
    def test_nvml_mapping_failure_is_explicit_observational_metadata(self):
        with mock.patch.object(Path,'read_text',side_effect=FileNotFoundError('CPU fixture')):
            self.assertEqual(n.mapped_nvml_library()['status'],'unavailable')

    def test_capability_refusal_precedes_dynamic_library_loading(self):
        def refuse():raise ValueError('CPU-only unprepared fixture')
        with mock.patch.object(n.C,'CDLL') as loader:
            with self.assertRaisesRegex(ValueError,'unprepared'):n.NvmlReader('CPU-only',require_capability=refuse)
            loader.assert_not_called()

    def test_scalar_fields_and_all_five_host_function_envelopes_are_preserved(self):
        lib=library()
        with mock.patch.object(n.C,'CDLL',return_value=lib):reader=n.NvmlReader('CPU-only',require_capability=lambda:None)
        row=reader.read(0.)
        self.assertEqual(row['status'],'valid');self.assertEqual(row['utilization_percent'],99.)
        self.assertEqual(row['memory_used_bytes'],73<<30);self.assertAlmostEqual(row['power_watts'],400.123)
        self.assertEqual(len(row['function_envelopes']),5)
        self.assertTrue(all(t['status']==0 and t['start_monotonic_seconds']<=t['end_monotonic_seconds'] for t in row['function_envelopes']))
        self.assertIn('not isolated',row['function_envelope_scope'])
        self.assertEqual(lib.nvmlDeviceGetMemoryInfo.restype,C.c_int)
        reader.close();self.assertFalse(reader.initialized)

    def test_failed_power_and_optional_symbol_remain_explicit(self):
        lib=library(power_status=9);del lib.nvmlDeviceGetClockInfo
        with mock.patch.object(n.C,'CDLL',return_value=lib):reader=n.NvmlReader('CPU-only',require_capability=lambda:None)
        row=reader.read(0.)
        self.assertEqual(row['status'],'partial');self.assertIsNone(row['power_watts'])
        self.assertEqual(row['function_statuses']['nvmlDeviceGetPowerUsage'],9)
        self.assertIn('nvmlDeviceGetClockInfo',row['errors'])
        reader.close()

    def test_failed_handle_cannot_read_and_initialized_library_can_close(self):
        with mock.patch.object(n.C,'CDLL',return_value=library(handle_status=9)):
            reader=n.NvmlReader('CPU-only',require_capability=lambda:None)
        self.assertTrue(reader.initialized);self.assertIsNotNone(reader.reason)
        with self.assertRaisesRegex(RuntimeError,'HandleByUUID'):reader.read(0.)
        reader.close();reader.close()

    def test_failed_shutdown_cannot_be_reported_as_orderly_reader_close(self):
        lib=library();lib.nvmlShutdown=Fn(lambda:9)
        with mock.patch.object(n.C,'CDLL',return_value=lib):reader=n.NvmlReader('CPU-only',require_capability=lambda:None)
        with self.assertRaisesRegex(RuntimeError,'nvmlShutdown status 9'):reader.close()
        self.assertFalse(reader.initialized);reader.close()

    def test_call_start_precedes_function_and_failed_end_keeps_host_error(self):
        lib=library();called=[];events=[]
        def failure(*unused):
            called.append('inside');raise OSError('CPU-only function failure')
        lib.nvmlDeviceGetUtilizationRates=Fn(failure)
        def sink(event):
            if event['function']=='nvmlDeviceGetUtilizationRates':
                if event['phase']=='start':self.assertEqual(called,[])
                else:self.assertEqual(called,['inside'])
                events.append(event)
        with mock.patch.object(n.C,'CDLL',return_value=lib):
            reader=n.NvmlReader('CPU-only',require_capability=lambda:None,event_sink=sink)
        sample=reader.read(0.)
        self.assertEqual(sample['status'],'partial');self.assertEqual([e['phase'] for e in events],['start','end'])
        self.assertIn('CPU-only function failure',events[-1]['error']);self.assertIsNone(reader.active_call)
        reader.close()


if __name__=='__main__':unittest.main()
