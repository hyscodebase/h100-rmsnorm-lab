"""Closed predecessor-byte gate; no subprocess, native or GPU execution."""
import hashlib
import json
from pathlib import Path
import re

PATH = 'results/packing-row-factorial/summary.json'


def check(root, metadata, *, read=None, published=None):
    root = Path(root).resolve()
    if (metadata.get('path') != PATH or metadata.get('complete_required') is not True
            or not re.fullmatch('[a-f0-9]{64}', str(metadata.get('sha256')))
            or not re.fullmatch('[a-f0-9]{40}', str(metadata.get('publication_revision')))):
        raise ValueError('Completed preceding row-size publication is not bound')
    def local(name):
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe preceding evidence path')
        path = root / relative
        if not path.resolve().is_relative_to(root) or any(p.is_symlink() for p in (path, *path.parents) if p != root):
            raise ValueError('Symlink preceding evidence is unsupported')
        return path.read_bytes()
    reader = read if read is not None else local
    raw = reader(PATH)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != metadata['sha256']:
        raise ValueError('Preceding summary bytes changed')
    if published is not None and published(metadata['publication_revision'], PATH) != raw:
        raise ValueError('Preceding summary differs from literal published Git object')
    summary = json.loads(raw)
    if (summary.get('study_id') != 'paired-row-size-four-two-packing-20261201'
            or summary.get('dataset_state') != 'complete' or summary.get('registered') is not True
            or summary.get('successful_timing_units') != 18 or summary.get('observed_admitted_periods') != 144
            or summary.get('source', {}).get('qualification_revision') != 'b7dda0a29b48b1e7602bcfc56fae086af4f78165'
            or summary.get('source', {}).get('pipeline_pin_sha256') != '2f46faf43bd5aef5c7621df023198b6e1517bb6d1f8e91f93825e2d7ae11eb25'):
        raise ValueError('Preceding cohort is not the fully closed pinned 512/2048 study')
    inventory = summary.get('inputs_sha256')
    if not isinstance(inventory, dict) or not inventory:
        raise ValueError('Preceding complete input inventory is missing')
    records = [n for n in inventory if n.startswith('results/packing-row-factorial/collected/timing/records/')]
    if len(records) != 18:
        raise ValueError('Preceding closed record population differs')
    for name, expected in inventory.items():
        # Validate every path even when the caller supplies an audited Reader.
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts or not re.fullmatch('[a-f0-9]{64}', str(expected)):
            raise ValueError('Unsafe preceding inventory entry')
        if hashlib.sha256(reader(name)).hexdigest() != expected:
            raise ValueError('Preceding retained input changed: ' + name)
    return dict(summary_sha256=digest, publication_revision=metadata['publication_revision'],
                retained_inputs=len(inventory), closed_units=18, admitted_periods=144,
                scope='Retained published bytes only; no new native execution or independent human review')


SELECTION_PARENTS = (
    ('results/packing-row-factorial/summary.json','465f0c4ceb7a7e0a16ff537a3894c8ca58feff2f9eaee307db6ea3e4a62a69fa'),
    ('results/packing-midpoint-continuation/summary.json','64bbff24de86b408f1ef52b7be2ecd4ad0e7274d72daf377b74b1e067d95a8ab'),
)
SELECTION_PUBLICATION = 'bb28248f3b0bfc9bb4a9ea473f3f7dcab6db5ab1'


def check_selection(root, metadata, *, read=None, published=None):
    """Both completed selection cohorts, including every retained input byte."""
    root=Path(root).resolve()
    expected=[dict(path=name,sha256=digest,publication_revision=SELECTION_PUBLICATION,complete_required=True)
              for name,digest in SELECTION_PARENTS]
    if metadata!=expected:raise ValueError('Both literal completed selection parents must be bound')
    def local(name):
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe selection input path')
        path=root/relative
        if not path.resolve().is_relative_to(root) or any(p.is_symlink() for p in (path,*path.parents) if p!=root):
            raise ValueError('Unsafe selection input symlink')
        return path.read_bytes()
    reader=read if read is not None else local
    result=[]
    for item in expected:
        raw=reader(item['path'])
        if hashlib.sha256(raw).hexdigest()!=item['sha256']:raise ValueError('Selection summary bytes changed')
        if published is not None and published(SELECTION_PUBLICATION,item['path'])!=raw:
            raise ValueError('Selection summary differs from literal publication')
        summary=json.loads(raw)
        if (summary.get('dataset_state')!='complete' or summary.get('registered') is not True
                or summary.get('successful_timing_units')!=18 or summary.get('observed_admitted_periods')!=144):
            raise ValueError('Selection cohort is not fully complete')
        inventory=summary.get('inputs_sha256')
        if not isinstance(inventory,dict) or not inventory:raise ValueError('Selection inventory is missing')
        for name,digest in inventory.items():
            relative=Path(name)
            if relative.is_absolute() or '..' in relative.parts or not re.fullmatch('[a-f0-9]{64}',str(digest)):
                raise ValueError('Unsafe selection inventory entry')
            if hashlib.sha256(reader(name)).hexdigest()!=digest:raise ValueError('Selection retained input changed: '+name)
        result.append(dict(path=item['path'],sha256=item['sha256'],retained_inputs=len(inventory),closed_units=18,admitted_periods=144))
    return result
