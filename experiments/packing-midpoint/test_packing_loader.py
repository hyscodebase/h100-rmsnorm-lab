"""CPU alias/lifecycle tests with fake JIT; no kernel compilation/execution proof."""
import ast
import hashlib
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import packing_loader

ROOT=Path(__file__).resolve().parents[2]


class FakeJit:
    def __init__(self,fn): self.fn=fn


def original_two_loader():
    path=ROOT/'experiments/current-two-physical-qualification/qualification.py'
    tree=ast.parse(path.read_text())
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='load_candidate')
    namespace={'sys':sys,'importlib':__import__('importlib')}
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(path),'exec'),namespace)
    return SimpleNamespace(load_candidate=namespace['load_candidate'])


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.names=('triton','triton.language','grouped_kernel','candidate_kernel')
        self.saved={n:sys.modules.get(n) for n in self.names}
        for n in self.names:sys.modules.pop(n,None)
        self.hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in (
            ROOT/'experiments/rmsnorm-residual/vllm/grouped_kernel.py',
            ROOT/'experiments/current-four-physical-qualification/candidate_kernel.py',
            ROOT/'experiments/current-two-physical-qualification/candidate_kernel.py')}

    def tearDown(self):
        for n,v in self.saved.items():
            if v is None:sys.modules.pop(n,None)
            else:sys.modules[n]=v

    def call(self,**overrides):
        options=dict(require_capability=lambda:None,assert_supervised_worker=lambda:None,
            assert_retained_lock=lambda:None,expected_source_hashes=self.hashes,
            sha=lambda b:hashlib.sha256(b).hexdigest(),two_helper=original_two_loader())
        options.update(overrides)
        return packing_loader.load_pair(ROOT,**options)

    def fake_triton(self):
        language=ModuleType('triton.language');language.constexpr=object()
        triton=ModuleType('triton');triton.jit=FakeJit;triton.language=language
        sys.modules['triton']=triton;sys.modules['triton.language']=language

    def test_preserves_four_globals_after_original_two_load(self):
        self.fake_triton()
        four,two,retained=self.call()
        self.assertIs(four,retained['candidate_kernel'].fused_four_physical_late_round)
        self.assertIs(four.__globals__,retained['candidate_kernel'].__dict__)
        self.assertIsNot(four.__globals__,two.__globals__)
        self.assertIn('four_physical_late_round',four.__globals__)
        self.assertIn('two_physical_late_round',two.__globals__)
        self.assertIsNot(retained['grouped_kernel'],sys.modules['grouped_kernel'])
        self.assertIs(four.__globals__['_updated'],retained['grouped_kernel']._updated)
        self.assertIs(two.__globals__['_updated'],sys.modules['grouped_kernel']._updated)

    def test_unknown_alias_is_preserved_and_rejected(self):
        for name in ('grouped_kernel','candidate_kernel'):
            with self.subTest(name=name):
                sentinel=ModuleType(name);sys.modules[name]=sentinel
                with self.assertRaisesRegex(ValueError,'before the dual-loader'):self.call()
                self.assertIs(sys.modules[name],sentinel);del sys.modules[name]

    def test_source_change_is_rejected_before_candidate_imports(self):
        hashes=dict(self.hashes);hashes[next(iter(hashes))]='0'*64
        with self.assertRaisesRegex(ValueError,'source differs'):self.call(expected_source_hashes=hashes)
        self.assertNotIn('candidate_kernel',sys.modules);self.assertNotIn('triton',sys.modules)

    def test_every_runtime_guard_precedes_imports(self):
        def refuse():raise ValueError('guard refused')
        for guard in ('require_capability','assert_supervised_worker','assert_retained_lock'):
            with self.subTest(guard=guard):
                with self.assertRaisesRegex(ValueError,'guard refused'):self.call(**{guard:refuse})
                self.assertNotIn('candidate_kernel',sys.modules);self.assertNotIn('triton',sys.modules)


if __name__=='__main__':unittest.main()
