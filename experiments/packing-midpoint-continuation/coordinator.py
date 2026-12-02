"""Explicit user-authorized continuation; original native controller unchanged."""
import argparse,json,sys,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/packing-midpoint'))
import campaign as c
import continuation_contract as cc
k=c.k
local_lock,coordinator_signals,resume_records=c.local_lock,c.coordinator_signals,c.resume_records
stage_paths,write_json,now,key=c.stage_paths,c.write_json,c.now,c.key
request_for,atomic,unpack,accept_transport=c.request_for,c.atomic,c.unpack,c.accept_transport

def jobs(plan,stage):
    if stage!='timing':raise ValueError('No continuation pilot or recalibration')
    return [tuple(row) for row in cc.load()['remaining_jobs']]

def guarded_runner(request,config,*,capture_dir):
    cc.source_pin()
    result=c.ssh_unit(request,config,capture_dir=capture_dir)
    cc.source_pin()
    return result

def run_campaign(plan, config_path, stage="timing", *, prepare=cc.prepare_binding, runner=guarded_runner):
    k.require_registered(plan)  # First: false draft never parses config or writes state.
    config, binding, evidence = prepare(plan, config_path, stage)
    state, canonical_dir = stage_paths(config, stage)
    with local_lock(Path(config["local"]["state_dir"])), local_lock(k.ROOT/".lab/packing-midpoint/coordinator"), coordinator_signals():
        completed = resume_records(plan, config, binding, evidence, stage)
        observed=sorted(completed,key=lambda job:completed[job]["started_utc"])
        if observed!=jobs(plan,stage)[:len(observed)]:raise ValueError("Continuation chronology differs")
        if any(record["status"] == "numerical_rejection" for record in completed.values()):
            return dict(state="numerical_rejection", completed_units=len(completed), next_unit_started=False), 2
        if not (state / "binding.json").exists():
            write_json(state / "binding.json", binding)
        for job in jobs(plan, stage):
            if job in completed:
                continue
            if (Path(config["local"]["state_dir"]) / "PAUSED").exists():
                return dict(state="paused", completed_units=len(completed)), 0
            mode, pool, seed = job
            attempt = state / "attempts" / (key(*job) + "-" + str(uuid.uuid4()))
            attempt.mkdir(parents=True)
            receipt = dict(schema_version=1, phase="started", mode=mode, pool=pool, seed=seed,
                           started_utc=now(), binding_sha256=binding["binding_sha256"], attempt=attempt.name,
                           execution_status="Unconfirmed until actual closed public-supervisor record is fetched")
            write_json(attempt / "receipt.json", receipt)
            try:
                request = request_for(plan, config, binding, *job)
                write_json(attempt / "request.json", request)
                result = runner(request, config, capture_dir=attempt)
                atomic(attempt / "ssh.stdout.tar.gz", result["stdout"])
                atomic(attempt / "ssh.stderr", result["stderr"])
                write_json(attempt / "ssh.json", {name: result[name] for name in ("returncode", "timed_out")})
                for name in ("ssh.stdout.partial", "ssh.stderr.partial"):
                    (attempt / name).unlink(missing_ok=True)
                if result["returncode"] != 0 or result["timed_out"]:
                    raise ValueError("SSH/transport failure; preserve uncertain remote progress without retry")
                files = unpack(result["stdout"])
                for name, data in files.items():
                    atomic(attempt / "downloaded" / name, data)
                code, record = accept_transport(plan, config, binding, evidence, *job, files)
                destination = canonical_dir / (key(*job) + ".json")
                if destination.exists():
                    raise ValueError("Unexpected existing canonical record; preserve both histories")
                atomic(destination, files["record.json"])
                receipt.update(phase="accepted", finished_utc=now(), cli_returncode=code, outcome=record["status"],
                               files_sha256={name: k.sha(data) for name, data in files.items()},
                               transport_sha256={name: k.sha((attempt / name).read_bytes()) for name in
                                                 ("request.json", "ssh.json", "ssh.stdout.tar.gz", "ssh.stderr")},
                               execution_status="Public supervisor closed; actual record and artifacts retained")
                write_json(attempt / "receipt.json", receipt)
                completed[job] = record
                if code == 2:
                    return dict(state="numerical_rejection", completed_units=len(completed), next_unit_started=False), 2
            except BaseException as exc:
                # An interrupt after the closing rename must not overwrite an
                # already durable accepted receipt and turn known data ambiguous.
                durable = json.loads((attempt / "receipt.json").read_bytes())
                if durable.get("phase") != "accepted":
                    receipt.update(phase="aborted", finished_utc=now(), error=type(exc).__name__ + ": " + str(exc))
                    write_json(attempt / "receipt.json", receipt)
                raise
        return dict(state="complete", stage=stage, completed_units=len(completed),
                    scope="Closed pilot" if stage == "pilot" else "Closed fixed-work timing units"), 0

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true');parser.add_argument('--pause',action='store_true')
    args=parser.parse_args();plan=k.load_plan();config_path=ROOT/cc.NS/'reviewed-config.json'
    if args.pause:
        config,_=c.load_config(config_path);write_json(Path(config['local']['state_dir'])/'PAUSED',dict(requested_utc=now(),reason='User requested stop'))
        print(json.dumps(dict(state='pausing')));return 0
    if args.run:
        result,code=run_campaign(plan,config_path);print(json.dumps(result));return code
    config,binding,_=cc.prepare_binding(plan,config_path,'timing')
    print(json.dumps(dict(state='ready',remaining_jobs=jobs(plan,'timing'),binding_sha256=binding['binding_sha256'],original_controller_unchanged=True)));return 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,OSError,KeyError) as exc:print(json.dumps(dict(state='refused',type=type(exc).__name__,reason=str(exc))));raise SystemExit(1)
