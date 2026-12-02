"""CPU-only scope refusal; no actual native sampler qualification is performed."""
import unittest
from unittest import mock

import native_qualification as native


class NativeScopeCPU(unittest.TestCase):
    def test_gpu_or_unsealed_scope_cannot_run_native_qualification_action(self):
        with mock.patch.object(native.protocol,'require_prepared',return_value={'capability_scope':'gpu'}), \
             mock.patch.object(native.gpu_lock,'assert_supervised_worker') as worker:
            with self.assertRaisesRegex(ValueError,'narrow source capability'):
                native.run({},object(),None,{}, {},lambda:None)
            worker.assert_not_called()


if __name__=='__main__':unittest.main()
