"""CPU-only prefix/reset argument tests; fake tensors/JIT are not CUDA proof."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import reset_views as r

class Tensor:
    def __init__(self,rows=1024):self.shape=(rows,4096);self.dtype='torch.int16';self.device=SimpleNamespace(type='cuda')
    def is_contiguous(self):return True
    def stride(self):return (4096,1)
    def numel(self):return self.shape[0]*4096
    def data_ptr(self):return 4096

class PrefixReset(unittest.TestCase):
    def test_unprepared_refusal_precedes_cuda_capable_imports(self):
        def refuse():raise ValueError('unprepared')
        for guard in ('require_capability','assert_supervised_worker','assert_retained_lock'):
            calls={k:Mock() for k in ('require_capability','assert_supervised_worker','assert_retained_lock')};calls[guard]=refuse
            with self.assertRaisesRegex(ValueError,'unprepared'):r.load_prepared(**calls)
    def test_full_path_uses_original_wrapper_unchanged(self):
        original=SimpleNamespace(reset_pair=Mock(return_value='full'),_reset_bits=Mock())
        a=r.ResetAdapter(original);args=tuple(Tensor(2048) for _ in range(4))
        self.assertEqual(a.reset_pair(*args),'full');original.reset_pair.assert_called_once_with(*args);original._reset_bits.assert_not_called()
    def test_prefix_grid_and_elements_are_per_slot(self):
        launch=Mock(return_value='prefix');kernel=Mock();kernel.__getitem__=Mock(return_value=launch)
        original=SimpleNamespace(reset_pair=Mock(),_reset_bits=kernel);args=tuple(Tensor() for _ in range(4))
        self.assertEqual(r.ResetAdapter(original).reset_pair(*args),'prefix')
        kernel.__getitem__.assert_called_once_with((4096,));launch.assert_called_once_with(*args,4194304,1024,num_warps=8);original.reset_pair.assert_not_called()
    def test_wrong_rows_or_whole_pool_shapes_rejected(self):
        for rows in (256,1152,4096):
            with self.assertRaises(ValueError):r.checked_rows(tuple(Tensor(rows) for _ in range(4)))
        args=[Tensor() for _ in range(4)];args[1].shape=(2048,4096)
        with self.assertRaises(ValueError):r.checked_rows(args)

if __name__=='__main__':unittest.main()
