"""Child source capability only; cannot mint a prepared CUDA runtime token."""
from dataclasses import dataclass, field
import os
from pathlib import Path

import protocol

_SEAL = object()


@dataclass(frozen=True)
class ChildSource:
    pid: int
    plan_sha256: str
    pipeline_pin_sha256: str
    qualification_revision: str
    _seal: object = field(repr=False)


def verify(plan, pipeline_pin, expected_sha256, *, root=protocol.ROOT):
    protocol.require_registered(plan)  # Before path/file/Git/native operations.
    path = Path(pipeline_pin)
    if path.is_symlink() or not path.is_file():
        raise ValueError('Child requires a regular external source pin')
    raw = path.read_bytes()
    digest = protocol.sha(raw)
    if digest != expected_sha256:
        raise ValueError('Child external source pin differs from parent binding')
    identity = protocol.pipeline_pin_identity(plan, path, root=root)
    if identity['pipeline_pin_sha256'] != digest:
        raise ValueError('Child source pin changed during literal verification')
    return ChildSource(pid=os.getpid(), plan_sha256=protocol.sha(protocol.canonical(plan)),
        pipeline_pin_sha256=digest, qualification_revision=identity['qualification_revision'], _seal=_SEAL)


def require(capability, plan):
    if (not isinstance(capability, ChildSource) or capability._seal is not _SEAL
            or capability.pid != os.getpid()
            or capability.plan_sha256 != protocol.sha(protocol.canonical(plan))):
        raise ValueError('This child lacks a verified immutable source capability')
    return dict(scope='sampler source only; no CUDA runtime capability',
        pipeline_pin_sha256=capability.pipeline_pin_sha256,
        qualification_revision=capability.qualification_revision, plan_sha256=capability.plan_sha256)
