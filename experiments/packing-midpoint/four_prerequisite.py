"""Authenticate the original four-packing qualification using CPU/file reads only."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

EXPECTED = {'experiments/four-physical-c-buffer-pipeline/protocol.py': '88aaa99faf325f24eee66198418ac3d9462b5f0d28d880763d7abc03776840fa', 'experiments/four-physical-c-buffer-pipeline/plan.json': '462bccff9e13c388b5e14f5ce2626d0528d2cba8cef8d870d16aa80891f27cb3'}


def four_evidence(root, *, reader=None, publication_check=True):
    root=Path(root).resolve()
    read=(lambda name:(root/name).read_bytes()) if reader is None else reader.read
    sha=lambda b:hashlib.sha256(b).hexdigest()
    for name,digest in EXPECTED.items():
        if sha(read(name))!=digest:raise ValueError('Four-packing prerequisite source changed: '+name)
    path=root/'experiments/four-physical-c-buffer-pipeline/protocol.py'
    spec=importlib.util.spec_from_file_location('_direct_packing_four_prerequisite',path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    plan=json.loads(read('experiments/four-physical-c-buffer-pipeline/plan.json'));module.require_registered(plan)
    reg=plan['registration'];base=Path('results/current-four-physical-qualification')
    names=dict(summary=Path(reg['prior_ablation_summary_path']),audit=base/'MATCHED_PREDECESSOR.json',
        pin=base/'SOURCE_PIN.json',identity=base/'SOURCE_IDENTITY.json',manifest=base/'BUILD_MANIFEST.json',
        reporter=Path(reg['prior_qualification_report_path']))
    raw={n:read(p) for n,p in names.items()}
    wanted=dict(summary=reg['prior_ablation_summary_sha256'],audit=reg['matched_predecessor_sha256'],
        pin=reg['prior_ablation_source_pin_sha256'],manifest=reg['prior_ablation_manifest_sha256'],reporter=reg['prior_qualification_report_sha256'])
    for name,digest in wanted.items():
        if sha(raw[name])!=digest:raise ValueError('Four-packing positive prerequisite differs: '+name)
    summary,audit,pin,identity,manifest=(json.loads(raw[n]) for n in ('summary','audit','pin','identity','manifest'))
    identity=identity.get('source_identity',identity)
    module.validate_positive_ablation_summary(summary,reg)
    if (audit!=summary['matched_predecessor'] or audit.get('all_matched') is not True
            or pin['controller']!=summary['source']['controller']
            or sha(module.canonical(pin['controller']))!=reg['prior_ablation_controller_sha256']
            or pin['source_identity_sha256']!=sha(module.canonical(identity))
            or manifest['source_identity_sha256']!=pin['source_identity_sha256']
            or manifest['extension']['sha256']!=reg['prior_ablation_extension_sha256']):
        raise ValueError('Four-packing source/build/matched-reference identity differs')
    if sha(module.canonical(identity))!=reg['prior_qualification_source_identity_sha256']:
        raise ValueError('Four-packing source identity changed')
    sources={name:descriptor for category in ('candidate','fixture_origins') for name,descriptor in identity[category]['sources'].items()}
    for name,digest in pin['controller'].items():
        if sha(read(name))!=digest:raise ValueError('Four-packing frozen controller changed: '+name)
    for name,descriptor in sources.items():
        if sha(read(name))!=descriptor['sha256']:raise ValueError('Four-packing candidate/fixture source changed: '+name)
    if publication_check:
        def blob(revision,name):
            return subprocess.run(['git','-C',str(root),'cat-file','blob',revision+':'+str(name)],check=True,capture_output=True,timeout=30).stdout
        for name,path in names.items():
            if blob(reg['prior_ablation_publication_revision'],path)!=raw[name]:raise ValueError('Four-packing published evidence differs: '+name)
        for name,digest in pin['controller'].items():
            if sha(blob(reg['prior_ablation_qualification_revision'],name))!=digest:raise ValueError('Four-packing literal controller differs: '+name)
        for name,descriptor in sources.items():
            if sha(blob(descriptor['source_revision'],name))!=descriptor['sha256']:raise ValueError('Four-packing literal source differs: '+name)
    return dict(proof=dict(summary_sha256=sha(raw['summary']),source_pin_sha256=sha(raw['pin']),
        manifest_sha256=sha(raw['manifest']),source_identity_sha256=sha(module.canonical(identity)),
        qualification_revision=reg['prior_ablation_qualification_revision'],codegen=reg['qualified_candidate_codegen']),
        source_files={n:d['sha256'] for n,d in sources.items()},controller=pin['controller'],registration=reg)
