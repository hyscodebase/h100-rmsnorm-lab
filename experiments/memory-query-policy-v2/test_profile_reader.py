"""Mocked ABI tests; no actual dynamic library or device query."""
import unittest
from unittest import mock

import nvml_reader as n
from test_nvml_reader import Fn, library
from query_coverage import validate_profile


class QueryPolicyReaderCPU(unittest.TestCase):
    def reader(self,lib,profile):
        with mock.patch.object(n.C,'CDLL',return_value=lib):
            return n.NvmlReader('CPU-only',require_capability=lambda:None,profile=profile)

    def test_omitted_profile_does_not_resolve_or_call_memory_symbol(self):
        lib=library();del lib.nvmlDeviceGetMemoryInfo
        reader=self.reader(lib,'omit_memory_info');row=reader.read(0.)
        self.assertEqual(row['status'],'valid');self.assertEqual(len(row['function_envelopes']),4)
        self.assertNotIn('nvmlDeviceGetMemoryInfo',row['function_statuses'])
        self.assertEqual(row['memory_info_policy'],'omitted_by_design')
        validate_profile(row,'omit_memory_info');reader.close()

    def test_full_profile_really_invokes_memory_and_preserves_value(self):
        lib=library();called=[];old=lib.nvmlDeviceGetMemoryInfo
        def call(*args):called.append(True);return old(*args)
        lib.nvmlDeviceGetMemoryInfo=Fn(call)
        reader=self.reader(lib,'full_scalar');row=reader.read(0.)
        self.assertEqual(called,[True]);self.assertEqual(row['memory_used_bytes'],73<<30)
        self.assertEqual(len(row['function_envelopes']),5);validate_profile(row,'full_scalar');reader.close()

    def test_common_field_failure_is_not_hidden_by_omission(self):
        reader=self.reader(library(power_status=9),'omit_memory_info');row=reader.read(0.)
        self.assertEqual(row['status'],'partial');self.assertIsNone(row['power_watts'])
        self.assertIn('nvmlDeviceGetPowerUsage',row['errors']);reader.close()

    def test_unknown_profile_and_unprepared_capability_refuse_before_loading(self):
        with mock.patch.object(n.C,'CDLL') as load:
            with self.assertRaisesRegex(ValueError,'profile'):
                n.NvmlReader('CPU-only',require_capability=lambda:None,profile='other')
            load.assert_not_called()
        def refuse():raise ValueError('Unprepared CPU fixture')
        with mock.patch.object(n.C,'CDLL') as load:
            with self.assertRaisesRegex(ValueError,'Unprepared'):
                n.NvmlReader('CPU-only',require_capability=refuse,profile='omit_memory_info')
            load.assert_not_called()


if __name__=='__main__':unittest.main()
