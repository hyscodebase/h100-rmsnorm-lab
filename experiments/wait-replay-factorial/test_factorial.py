"""CPU-only regressions for the provisional window-only factorial controller."""
import copy
import csv
import hashlib
import importlib.util
import json
import contextlib
import io
import os
import subprocess
import tempfile
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import campaign as c


def private_plan():
    """Copied synthetic protocol; never use the live activation/selection state."""
    plan=copy.deepcopy(c.PLAN)
    plan.update(registered=False,shapes=[[3328,4096]],modes=["A","B","C","D"],
        qualification_seed=6400,timing_seeds=[6401,6402,6403,6404],optional=[],
        arms={"A":{"replays":32,"wait_policy":"spin"},"B":{"replays":32,"wait_policy":"blocking"},
              "C":{"replays":"selected","wait_policy":"spin"},"D":{"replays":"selected","wait_policy":"blocking"}},
        williams_rows=[["A","B","D","C"],["B","C","A","D"],["C","D","B","A"],["D","A","C","B"]])
    plan["selection"].update(state="provisional",reviewed_source_revision=None,
        reviewed_summary_sha256=None,reviewed_primary_sha256=None,selected_replays={"r3328-w4096":8})
    plan["primary"]=[[arm,3328,4096,seed] for index,seed in enumerate(plan["timing_seeds"])
                     for arm in plan["williams_rows"][index]]
    return plan


class PrivatePlanTests(unittest.TestCase):
    def setUp(self):
        # Even a finalized live plan must never activate a test's run() path.
        current=patch.object(c,"PLAN",private_plan())
        current.start()
        self.addCleanup(current.stop)


def load_unit():
    spec = importlib.util.spec_from_file_location("factorial_unit_regression", Path(__file__).with_name("unit.py"))
    unit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(unit)
    return unit


def envelope(scope, kind, start, end, cpu=100, process=200, padding=0):
    return dict(scope=scope, kind=kind, wall_start_ns=start-padding, wall_end_ns=end+padding,
                wall_ns=end-start+2*padding, thread_cpu_start_ns=1000-padding,
                thread_cpu_end_ns=1000+cpu+padding, thread_cpu_ns=cpu+2*padding,
                process_cpu_start_ns=2000-padding, process_cpu_end_ns=2000+process+padding,
                process_cpu_ns=process+2*padding)


def window(rows, replays, minimum):
    bursts = [dict(start_s=.01, end_s=minimum/2, cuda_ms=minimum*500),
              dict(start_s=minimum/2+.01, end_s=minimum, cuda_ms=minimum*500)]
    graphs = 2*8*replays
    return dict(start_s=0., end_s=minimum, wall_seconds=minimum, bursts=bursts,
                started_utc="2026-12-01T00:00:00+00:00", finished_utc="2026-12-01T00:02:00+00:00",
                attempted_graphs=graphs, completed_graphs=graphs,
                normalized_rows=graphs*32*rows, cuda_ms=minimum*1000)


def fixture(mode="D", rows=3328):
    configuration = c.arm_configuration(mode, rows, 4096)
    replays = configuration["replay_contract"]["replays_per_stream_per_burst"]
    blocks, windows = [], []
    for number in range(4):
        measured = window(rows, replays, 60)
        measured["warmup"] = window(rows, replays, 1)
        blocks.append(measured)
        for kind, scientific in (("warmup", measured["warmup"]), ("measured", measured)):
            inner = envelope(c.contract.INNER_SCOPE, kind, 0, round(scientific["end_s"]*1e9))
            outer = envelope(c.contract.OUTER_SCOPE, kind, 0, round(scientific["end_s"]*1e9), padding=10)
            scientific.update(cpu_envelope=inner, wrapper_cpu_envelope=outer)
            windows.append(dict(sequence=len(windows), kind=kind,
                minimum_seconds=1 if kind=="warmup" else 60, origin_perf_counter_s=0.,
                wall_seconds=scientific["wall_seconds"], cuda_ms=scientific["cuda_ms"],
                normalized_rows=scientific["normalized_rows"], native_burst_before=True,
                native_burst_after=True, cpu_envelope=copy.deepcopy(inner),
                wrapper_cpu_envelope=copy.deepcopy(outer),
                cgroup_before={"kind":"unavailable","values":{}}, cgroup_after={"kind":"unavailable","values":{}}))
    return dict(configuration_contract=configuration, replay_contract=configuration["replay_contract"],
        qualification_replay_checks=[], timing={"blocks":blocks},
        diagnostics=dict(mode="window_only",burst_cpu=None,burst_stages=None,windows=windows),
        event_wait=dict(policy=configuration["wait_policy"], end_event_requests=[configuration["end_event_constructor"]]))


def qualified(mode="D", rows=3328):
    result=fixture(mode,rows)
    result["timing"]=None
    result["diagnostics"]["windows"]=[]
    checks={name:{"synthetic":True} for name in (c.original.d.chain.REFERENCE,*c.original.d.chain.BACKENDS)}
    result["numerical"]={"graph_checks":checks}
    result["qualification_replay_checks"]=[dict(backend=name,requested_replays=1,
        executed_replays=result["replay_contract"]["replays_per_stream_per_burst"],streams=8,
        normalized_rows=result["replay_contract"]["normalized_rows_per_burst"],cuda_ms=1.,
        post_graph_checks_sha256=c.original.ev.sha(c.original.ev.canonical(check))) for name,check in checks.items()]
    return result


def synthetic_selection_fixture(fail_r8_small=False, all_fail=False):
    """Private fabricated acceptance data; never a GPU measurement or export."""
    plan=copy.deepcopy(c.PLAN)
    plan["registered"]=True
    plan["selection"].update(state="final",reviewed_source_revision="b"*40)
    summary=dict(campaign_revision=c.contract.PRIOR_CAMPAIGN,historical_revision=plan["historical_revision"],
        controller_sha256=c.contract.PRIOR_CONTROLLER,observed_controller_counts={c.contract.PRIOR_CAMPAIGN:24},
        closed_units=24,qualification_units=6,registered_qualification_units=6,timing_units=18,
        registered_timing_units=18,complete_candidate_pairs=12,registered_candidate_pairs=12,
        complete_strategy_sets=6,registered_strategy_sets=6,matched_backend_pairs=24,qualification_replay_probes=18,
        state="complete",missing_units=[],failed_units=[],cpu_per_row_ratio_ceiling=.5,
        wall_rate_ratio_floor=.99,cuda_rate_ratio_floor=.99,replay_counts={"r1":1,"r8":8,"r32":32})
    primary=[]
    for rows,width in c.contract.PRIOR_SHAPES:
        for seed in c.contract.PRIOR_SEEDS:
            for backend in c.contract.PRIOR_BACKENDS:
                for candidate in ("r1","r8"):
                    cpu=.75 if all_fail or (fail_r8_small and rows==1536 and candidate=="r8") else .25
                    item=dict(rows=rows,width=width,seed=seed,backend=backend,candidate_strategy=candidate,
                        reference_strategy="r32",complete_strategy_pair=True,evaluable=True,
                        reference_campaign_revision=c.contract.PRIOR_CAMPAIGN,candidate_campaign_revision=c.contract.PRIOR_CAMPAIGN,
                        reference_replays_per_stream=32,candidate_replays_per_stream=int(candidate[1:]),
                        cpu_per_row_ratio=cpu,wall_rate_ratio=1.,cuda_rate_ratio=1.,
                        reference_thread_cpu_seconds_per_row=1.,candidate_thread_cpu_seconds_per_row=cpu,
                        reference_wall_rows_s=10.,candidate_wall_rows_s=10.,reference_cuda_rows_s=10.,candidate_cuda_rows_s=10.,
                        cpu_criterion_passed=cpu<=.5,wall_criterion_passed=True,cuda_criterion_passed=True,
                        operational_screen_passed=cpu<=.5)
                    primary.append(item)
    selected={} if all_fail else {"r1536-w4096":1 if fail_r8_small else 8,"r3328-w4096":8}
    plan["selection"]["selected_replays"]=selected
    plan["shapes"]=[list(shape) for shape in c.contract.PRIOR_SHAPES if f"r{shape[0]}-w{shape[1]}" in selected]
    plan["primary"]=[[arm,*shape,seed] for index,seed in enumerate(plan["timing_seeds"])
                     for arm in plan["williams_rows"][index] for shape in plan["shapes"]]
    return plan,summary,primary


def selection_payloads(plan,summary,primary):
    summary_bytes=c.original.ev.canonical(summary)
    output=io.StringIO(newline="")
    writer=csv.DictWriter(output,fieldnames=list(primary[0]))
    writer.writeheader(); writer.writerows(primary)
    primary_bytes=output.getvalue().encode()
    plan["selection"].update(reviewed_summary_sha256=hashlib.sha256(summary_bytes).hexdigest(),
        reviewed_primary_sha256=hashlib.sha256(primary_bytes).hexdigest())
    pin=c.original.ev.canonical(dict(campaign_revision=c.contract.PRIOR_CAMPAIGN,controller=c.contract.PRIOR_CONTROLLER))
    return summary_bytes,primary_bytes,pin


class SelectionEvidenceTests(PrivatePlanTests):
    def test_null_or_invalid_review_and_static_mapping_refused(self):
        plan,summary,primary=synthetic_selection_fixture()
        selection_payloads(plan,summary,primary)
        for field in ("reviewed_source_revision","reviewed_summary_sha256","reviewed_primary_sha256"):
            for value in (None,"not-hex"):
                wrong=copy.deepcopy(plan); wrong["selection"][field]=value
                with self.subTest(field=field,value=value),self.assertRaisesRegex(ValueError,"review provenance"):
                    c.contract.require_registered(wrong)
        for shape,map_ in (([[3328,4096]],{"r3328-w4096":32}),([[2048,4096]],{"r2048-w4096":8}),
                           ([[3328,4096]],{"r1536-w4096":8}),([[3328,4096],[3328,4096]],{"r3328-w4096":8})):
            wrong=copy.deepcopy(plan); wrong["shapes"]=shape; wrong["selection"]["selected_replays"]=map_
            with self.subTest(shape=shape,map_=map_),self.assertRaises(ValueError):
                c.contract.require_registered(wrong)

    def test_full_matrix_largest_passing_and_all_fail_omission(self):
        for small_r8_fail,all_fail in ((False,False),(True,False),(False,True)):
            plan,summary,primary=synthetic_selection_fixture(small_r8_fail,all_fail)
            payloads=selection_payloads(plan,summary,primary)
            self.assertEqual(c.contract.verify_selection_evidence(plan,*payloads),plan["selection"]["selected_replays"])
            # Optional pin omission still checks the known six-controller identity.
            self.assertEqual(c.contract.verify_selection_evidence(plan,*payloads[:2]),plan["selection"]["selected_replays"])
        plan,summary,primary=synthetic_selection_fixture()
        payloads=selection_payloads(plan,summary,primary)
        plan["selection"]["selected_replays"]["r3328-w4096"]=1
        with self.assertRaisesRegex(ValueError,"largest passing"):
            c.contract.verify_selection_evidence(plan,*payloads)
        plan,summary,primary=synthetic_selection_fixture(all_fail=True)
        payloads=selection_payloads(plan,summary,primary)
        plan["shapes"]=[[3328,4096]]; plan["selection"]["selected_replays"]={"r3328-w4096":8}
        with self.assertRaisesRegex(ValueError,"largest passing"):
            c.contract.verify_selection_evidence(plan,*payloads)

    def test_wrong_hash_incomplete_prior_grid_or_nonfinite_ratio_refused(self):
        for mutation in ("hash","summary","grid","duplicate","nonfinite","flags","producer","pin","threshold","ratio"):
            plan,summary,primary=synthetic_selection_fixture()
            if mutation=="summary": summary["timing_units"]=17
            elif mutation=="grid": primary.pop()
            elif mutation=="duplicate": primary[-1]=copy.deepcopy(primary[0])
            elif mutation=="nonfinite": primary[0]["cpu_per_row_ratio"]=float("nan")
            elif mutation=="flags": primary[0]["cpu_criterion_passed"]=False
            elif mutation=="producer": primary[0]["candidate_campaign_revision"]="a"*40
            elif mutation=="threshold": summary["cpu_per_row_ratio_ceiling"]=.8
            elif mutation=="ratio": primary[0]["cpu_per_row_ratio"]=.3
            payloads=list(selection_payloads(plan,summary,primary))
            if mutation=="hash": plan["selection"]["reviewed_primary_sha256"]="0"*64
            elif mutation=="pin": payloads[2]=b"{}"
            with self.subTest(mutation=mutation),self.assertRaises((ValueError,KeyError)):
                c.contract.verify_selection_evidence(plan,*payloads)

    def test_local_wrapper_binds_exact_publication_blobs_before_launch(self):
        plan,summary,primary=synthetic_selection_fixture()
        payloads=selection_payloads(plan,summary,primary)
        paths=[c.ROOT/"results/replay-strategy"/name for name in ("summary.json","primary.csv","source-pin.json")]
        mapping=dict(zip(paths,payloads,strict=True))
        read=Path.read_bytes
        def read_bytes(path): return mapping[path] if path in mapping else read(path)
        with patch.object(c,"PLAN",plan),patch.object(Path,"read_bytes",read_bytes),patch.object(c.original.ev,"blob",side_effect=payloads) as blob:
            self.assertEqual(c.verify_selection_evidence(),plan["selection"]["selected_replays"])
            self.assertTrue(all(call.args[0]=="b"*40 for call in blob.call_args_list))
        with patch.object(c,"PLAN",plan),patch.object(Path,"read_bytes",read_bytes),patch.object(c.original.ev,"blob",return_value=b"changed"):
            with self.assertRaisesRegex(ValueError,"reviewed Git revision"):
                c.verify_selection_evidence()
        with patch.object(c,"PLAN",plan),patch.object(c,"verify_selection_evidence",side_effect=ValueError("selection rejected")),patch.object(
                c,"campaign_sources") as sources,patch.object(c.original,"run_one") as gpu:
            with self.assertRaisesRegex(ValueError,"selection rejected"): c.run()
            sources.assert_not_called(); gpu.assert_not_called()


class ScheduleAndRuntimeTests(PrivatePlanTests):
    def test_williams_positions_adjacencies_and_grid(self):
        orders=c.PLAN["williams_rows"]
        self.assertEqual(len(c.PLAN["primary"]),16)
        self.assertEqual(len({tuple(job) for job in c.PLAN["primary"]}),16)
        for arm in c.PLAN["modes"]:
            self.assertEqual(sorted(row.index(arm) for row in orders),[0,1,2,3])
        adjacent=[(left,right) for row in orders for left,right in zip(row,row[1:])]
        self.assertEqual(set(adjacent),{(a,b) for a in c.PLAN["modes"] for b in c.PLAN["modes"] if a!=b})
        self.assertEqual(len(adjacent),12)
        for index,seed in enumerate(c.PLAN["timing_seeds"]):
            self.assertEqual([job[0] for job in c.PLAN["primary"] if job[3]==seed],orders[index])
        self.assertEqual(len(list(c.jobs())),20)

    def test_queue_preflight_accepts_one_or_two_shapes_and_declared_interleaving(self):
        self.assertEqual(c.contract.verify_queue(c.PLAN),list(c.jobs()))
        plan,summary,primary=synthetic_selection_fixture()
        queue=c.contract.verify_queue(plan)
        self.assertEqual(len(queue),40)
        self.assertEqual(len(set(queue)),40)
        for shape in plan["shapes"]:
            self.assertEqual(sum(list(job[1:3])==shape for job in queue),20)
        # Grouping all jobs of one shape is another valid frozen interleaving.
        plan["primary"].sort(key=lambda job:job[1])
        self.assertEqual(len(c.contract.verify_queue(plan)),40)

    def test_queue_preflight_rejects_stale_shape_grid_before_any_transfer(self):
        plan,summary,primary=synthetic_selection_fixture()
        selection_payloads(plan,summary,primary)
        plan["primary"]=[job for job in plan["primary"] if job[1]==3328]
        with patch.object(c,"PLAN",plan),patch.object(c,"verify_selection_evidence") as selection,patch.object(
                c,"campaign_sources") as sources,patch.object(c.original.io_utils.lab,"worker_lock") as lock,patch.object(
                c.original,"transfer") as transfer,patch.object(c.original,"run_one") as gpu:
            with self.assertRaisesRegex(ValueError,"missing, duplicate or unknown"):
                c.run()
            selection.assert_not_called(); sources.assert_not_called(); lock.assert_not_called()
            transfer.assert_not_called(); gpu.assert_not_called()

    def test_queue_preflight_rejects_duplicate_missing_unknown_optional_and_wrong_order(self):
        for mutation in ("duplicate","missing","unknown","optional","order","arms","seed"):
            plan=copy.deepcopy(c.PLAN)
            if mutation=="duplicate": plan["primary"][-1]=copy.deepcopy(plan["primary"][0])
            elif mutation=="missing": plan["primary"].pop()
            elif mutation=="unknown": plan["primary"][0][1]=1536
            elif mutation=="optional": plan["optional"]=[copy.deepcopy(plan["primary"][0])]
            elif mutation=="order": plan["primary"][0],plan["primary"][1]=plan["primary"][1],plan["primary"][0]
            elif mutation=="arms": plan["modes"].pop()
            elif mutation=="seed": plan["timing_seeds"][-1]=6499
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):
                c.contract.verify_queue(plan)

    def test_scope_period_work_and_restore_after_exception(self):
        from sustained_report import verify_window
        original=(c.original.d.PERIOD,c.original.d.chain.base.BURST_REPLAYS)
        for replays in (1,8,32):
            config=copy.deepcopy(c.arm_configuration("D",3328,4096))
            config["replay_contract"]["replays_per_stream_per_burst"]=replays
            with self.assertRaisesRegex(RuntimeError,"probe"):
                with c.contract.runtime(config,c.original.d,c.original.d.chain.base,c.counter_protocol):
                    self.assertEqual(c.original.d.workload(4096).period_s,60)
                    verify_window(window(3328,replays,60),60,rows=3328)
                    with self.assertRaisesRegex(ValueError,"normalized row count"):
                        verify_window(window(3328,1 if replays!=1 else 32,60),60,rows=3328)
                    bad=window(3328,replays,60)
                    bad["bursts"][-2]["end_s"]=60
                    with self.assertRaisesRegex(ValueError,"first completed burst"):
                        verify_window(bad,60,rows=3328)
                    raise RuntimeError("probe")
            self.assertEqual((c.original.d.PERIOD,c.original.d.chain.base.BURST_REPLAYS),original)
            self.assertEqual(c.counter_protocol.BURST_REPLAYS,original[1])

    def test_transport_uses_longer_finite_timeout(self):
        with patch.object(c,"campaign_sources",return_value=("f"*40,{},"e"*40,{},{})),patch.object(
                c.original.io_utils,"git",side_effect=["test-host","/tmp/setup"]),patch.object(c.subprocess,"run") as call:
            c.transfer(3328,4096,6400,"a"*32,None,False)
            self.assertEqual(call.call_args.kwargs["timeout"],1060)
            self.assertIn("ssh",call.call_args.args[0])

    def test_remote_child_limit_and_cached_timeout_without_gpu(self):
        spec=importlib.util.spec_from_file_location("factorial_remote_cpu_stub",Path(__file__).with_name("remote.py"))
        remote=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(remote)
        plan=private_plan(); plan["registered"]=True; plan["selection"]["state"]="final"
        plan["selection"].update(reviewed_source_revision="b"*40, reviewed_summary_sha256="c"*64, reviewed_primary_sha256="d"*64)
        request=dict(rows=3328,width=4096,seed=6400,mode="D",attempt="a"*32,
            revision=plan["historical_revision"],campaign_revision="f"*40,qualification_sha256=None,cache_only=False,
            manifest={name:remote.digest((remote.ROOT/name).read_bytes()) for name in remote.d.SOURCES},
            controller={name:remote.digest((remote.ROOT/name).read_bytes()) for name in c.CONTROL_NAMES})
        class Child:
            pid=999; returncode=143
            def __init__(self): self.calls=[]
            def communicate(self,timeout=None):
                self.calls.append(timeout)
                if len(self.calls)==1: raise subprocess.TimeoutExpired("cpu-stub",timeout)
                return b"",b"stopped CPU stub"
        child=Child()
        previous=Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                Path("request.json").write_text(json.dumps(request))
                with patch.object(remote,"PLAN",plan),patch.dict(os.environ,{"XDG_CACHE_HOME":directory}),patch.object(
                        remote.d,"key",lambda r,w,s:f"r{r}-w{w}-s{s}"),patch.object(
                        remote.original,"snapshot",return_value={}),patch.object(
                        remote.subprocess,"Popen",return_value=child) as popen,patch.object(
                        remote.os,"killpg") as kill,contextlib.redirect_stdout(io.StringIO()) as output:
                    remote.execute("unused-assets")
                    record=json.loads(output.getvalue())["record"]
                    self.assertEqual(record["status"],"timeout")
                    self.assertEqual(child.calls,[1000,2])
                    self.assertEqual(kill.call_count,1)
                    self.assertEqual(popen.call_args.kwargs["env"]["FACTORIAL_ARM"],"D")
                request["cache_only"]=True
                Path("request.json").write_text(json.dumps(request))
                with patch.object(remote,"PLAN",plan),patch.dict(os.environ,{"XDG_CACHE_HOME":directory}),patch.object(
                        remote.d,"key",lambda r,w,s:f"r{r}-w{w}-s{s}"),patch.object(
                        remote.subprocess,"Popen") as unused,contextlib.redirect_stdout(io.StringIO()) as output:
                    remote.execute("unused-assets")
                    self.assertEqual(json.loads(output.getvalue())["origin"],"cached")
                    unused.assert_not_called()
            finally: os.chdir(previous)

    def test_exact_frozen_transport_native_collector_and_qualifier(self):
        script = r"""
import contextlib, importlib.util, inspect, json, sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
here=Path.cwd()/"experiments/wait-replay-factorial"
sys.path.insert(0,str(here))
spec=importlib.util.spec_from_file_location("transport_factorial_unit",here/"unit.py")
u=importlib.util.module_from_spec(spec); spec.loader.exec_module(u)
assert list(inspect.signature(u.ORIGINAL_WINDOW).parameters)==["runner","graphs","minimum_seconds","origin","rows"]
assert u.ORIGINAL_BURST is u.d.chain.base.Replay.burst
class Event:
    def __init__(self,**flags): self.flags=flags
    def record(self,stream): pass
    def synchronize(self): pass
    def elapsed_time(self,other): return 1.0
class Stream:
    def wait_event(self,event): pass
class Graph:
    def __init__(self): self.calls=0
    def replay(self): self.calls+=1
fake=SimpleNamespace(cuda=SimpleNamespace(Event=Event,Stream=Stream,stream=lambda stream:contextlib.nullcontext()))
config=u.contract.configuration(u.PLAN,"D",3328,4096); u.CONFIGURATION=config
works=[SimpleNamespace(stream=Stream()) for _ in range(8)]
graphs={name:[Graph() for _ in range(8)] for name in (u.d.chain.REFERENCE,*u.d.chain.BACKENDS)}
def checks(torch,runner,mapping,*args):
    for graph in mapping.values(): runner.burst(graph,1)
    return {"cpu_stub":True}
base=u.d.chain.base
with u.contract.runtime(config,u.d,base),u.d.row_count(3328),u.configured_replay(config):
    assert u.d.workload(4096).period_s==60
    runner=base.Replay(fake,works)
    assert runner.end.flags==config["end_event_constructor"]
    with patch.object(u,"ORIGINAL_VERIFY_OUTPUTS",checks):
        u.qualification_outputs(fake,runner,graphs,None,None,None)
    assert base.Replay.burst is u.ORIGINAL_BURST
    assert all(graph.calls==8 for group in graphs.values() for graph in group)
    assert [probe["executed_replays"] for probe in u.QUALIFICATION_REPLAY_CHECKS]==[8]*3
    # Fake only the collector clock, preserving literal frozen collector code.
    # Original clocks yield a first completed burst at 60 s without waiting.
    clock=iter([100.,100.,160.])
    with patch.object(base,"time",SimpleNamespace(perf_counter=lambda:next(clock))):
        native=u.ORIGINAL_WINDOW(runner,next(iter(graphs.values())),60,100.,rows=3328)
    assert native["wall_seconds"]==60 and len(native["bursts"])==1
    assert native["normalized_rows"]==8*8*32*3328
    # Boundary CPU wrapper executes the frozen collector using real CPU clocks.
    result=base.collect_window(runner,next(iter(graphs.values())),1e-9,__import__("time").perf_counter(),rows=3328)
    u.contract.verify_envelopes(u.WINDOWS[0],result,"warmup")
assert base.Replay.burst is u.ORIGINAL_BURST
assert base.collect_window is u.ORIGINAL_WINDOW
assert base.BURST_REPLAYS==32 and u.d.PERIOD==24
print(json.dumps({"native_frozen_collector":True,"qualification_actual_r":8,"actual_graph_replays_per_backend":64,"period_seconds":60,"gpu_used":False}))
"""
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name in c.original.d.SOURCES:
                data=subprocess.check_output(["git","show",c.PLAN["historical_revision"]+":"+name],cwd=c.ROOT)
                target=root/name; target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(data)
            for name in c.CONTROL_NAMES:
                target=root/name; target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes((c.ROOT/name).read_bytes())
            # The immutable old59/native code is literal. This copied draft plan
            # keeps smoke inputs independent of the repository's final selection.
            (root/"experiments/wait-replay-factorial/plan.json").write_text(json.dumps(private_plan()))
            completed=subprocess.run([sys.executable,"-c",script],cwd=root,capture_output=True,text=True,timeout=30)
            self.assertEqual(completed.returncode,0,completed.stderr)
            self.assertEqual(json.loads(completed.stdout)["gpu_used"],False)

    def test_draft_refuses_local_remote_and_unit_entry(self):
        draft=copy.deepcopy(c.PLAN)
        draft["registered"]=False
        draft["selection"].update(state="provisional",reviewed_source_revision=None,
            reviewed_summary_sha256=None,reviewed_primary_sha256=None)
        with patch.object(c,"PLAN",draft),patch.object(c,"campaign_sources") as source,patch.object(
                c,"verify_selection_evidence") as evidence,patch.object(c.original,"run_one") as gpu:
            with self.assertRaisesRegex(ValueError,"registered=false"):
                c.run()
            source.assert_not_called(); evidence.assert_not_called(); gpu.assert_not_called()
        spec=importlib.util.spec_from_file_location("factorial_remote_regression",Path(__file__).with_name("remote.py"))
        remote=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(remote)
        with patch.object(remote,"PLAN",copy.deepcopy(draft)),patch.object(remote.subprocess,"Popen") as child:
            with self.assertRaisesRegex(ValueError,"registered=false"):
                remote.execute("not-read")
            child.assert_not_called()
        unit=load_unit()
        with patch.object(unit,"PLAN",copy.deepcopy(draft)),patch("sys.argv",[
                "unit.py","--rows","3328","--width","4096","--seed","6400","--assets","missing"]),patch.object(
                unit.d.chain,"checkpoint") as checkpoint:
            with self.assertRaisesRegex(ValueError,"registered=false"):
                unit.main()
            checkpoint.assert_not_called()
        self.assertGreaterEqual(draft["transport_timeout_seconds"],draft["child_timeout_seconds"]+60)


class WindowTests(PrivatePlanTests):
    def test_all_arms_flags_and_envelope_validation(self):
        for arm in c.PLAN["modes"]:
            result=fixture(arm)
            c.verify_diagnostics(result,arm,3328,4096)
            c.verify_configuration(result,arm,3328,4096,6401)
            result["event_wait"]["end_event_requests"][0]["blocking"]=not result["event_wait"]["end_event_requests"][0]["blocking"]
            with self.assertRaisesRegex(ValueError,"constructor flags"):
                c.verify_diagnostics(result,arm,3328,4096)

    def test_process_cpu_can_exceed_wall_and_invalid_envelopes_fail(self):
        result=fixture()
        for window_ in result["diagnostics"]["windows"]:
            scientific=result["timing"]["blocks"][window_["sequence"]//2]
            if window_["kind"]=="warmup": scientific=scientific["warmup"]
            for field in ("cpu_envelope","wrapper_cpu_envelope"):
                env=window_[field]
                duration=200_000_000_000 + (20 if field=="wrapper_cpu_envelope" else 0)
                env["process_cpu_end_ns"]=env["process_cpu_start_ns"]+duration
                env["process_cpu_ns"]=duration
                scientific[field]=copy.deepcopy(env)
        c.verify_diagnostics(result,"D",3328,4096)
        for mutation in ("missing","delta","kind","containment","duplicate","partial","trace","native"):
            result=fixture()
            row=result["diagnostics"]["windows"][0]
            scientific=result["timing"]["blocks"][0]["warmup"]
            if mutation=="missing": del row["cpu_envelope"]
            elif mutation=="delta":
                row["cpu_envelope"]["thread_cpu_ns"]=-1
                scientific["cpu_envelope"]=copy.deepcopy(row["cpu_envelope"])
            elif mutation=="kind":
                row["cpu_envelope"]["kind"]="measured"
                scientific["cpu_envelope"]=copy.deepcopy(row["cpu_envelope"])
            elif mutation=="containment":
                for env in (row["cpu_envelope"],scientific["cpu_envelope"]):
                    env["wall_start_ns"]=100_000_000
                    env["wall_ns"]=env["wall_end_ns"]-env["wall_start_ns"]
            elif mutation=="duplicate": row["cpu_envelope"]["thread_cpu_ns"]+=1
            elif mutation=="partial": result["diagnostics"]["windows"].pop()
            elif mutation=="trace": row["trace"]=[]
            elif mutation=="native": row["native_burst_after"]=False
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                c.verify_diagnostics(result,"D",3328,4096)

    def test_native_window_wrapper_clock_order_and_restoration(self):
        unit=load_unit()
        config=c.arm_configuration("D",3328,4096)
        base=unit.d.chain.base
        original=(base.Replay.__init__,base.Replay.burst,base.collect_window)
        returned=window(3328,8,1)
        clocks=iter([0,100,200,300,400,500,600,700,1_000_000_100,1_000_000_200,1_000_000_300,1_000_000_400])
        def tick(): return next(clocks)
        with patch.object(unit,"ORIGINAL_WINDOW",return_value=returned), patch.object(unit,"cpu_snapshot",return_value={}), patch.object(
                unit.contract.time,"perf_counter_ns",side_effect=tick), patch.object(
                unit.contract.time,"thread_time_ns",side_effect=tick), patch.object(
                unit.contract.time,"process_time_ns",side_effect=tick):
            with unit.configured_replay(config):
                result=base.collect_window(None,None,1,0.,rows=3328)
                self.assertIs(base.Replay.burst,unit.ORIGINAL_BURST)
                unit.contract.verify_envelopes(unit.WINDOWS[0],result,"warmup")
        self.assertEqual((base.Replay.__init__,base.Replay.burst,base.collect_window),original)
        with self.assertRaisesRegex(RuntimeError,"probe"):
            with unit.configured_replay(config):
                raise RuntimeError("probe")
        self.assertEqual((base.Replay.__init__,base.Replay.burst,base.collect_window),original)
        with patch.object(base.Replay,"burst",lambda *args:None):
            with self.assertRaisesRegex(ValueError,"exact native"):
                unit.window_only(None,None,1,0.,rows=3328)


class QualificationTests(PrivatePlanTests):
    def test_constructor_requests_all_arms_preserve_other_events(self):
        unit=load_unit()
        class Event:
            def __init__(self,**flags): self.flags=flags
        torch=SimpleNamespace(cuda=SimpleNamespace(Event=Event,Stream=lambda:object()))
        works=[SimpleNamespace(stream=object()) for _ in range(8)]
        for arm in c.PLAN["modes"]:
            config=c.arm_configuration(arm,3328,4096)
            with unit.configured_replay(config):
                runner=unit.d.chain.base.Replay(torch,works)
                self.assertEqual(runner.end.flags,config["end_event_constructor"])
                self.assertEqual(runner.begin.flags,{"enable_timing":True})
                self.assertEqual([event.flags for event in runner.done],[{}]*8)
                self.assertIs(unit.d.chain.base.Replay.burst,unit.ORIGINAL_BURST)
        self.assertEqual(len(unit.END_EVENT_REQUESTS),4)

    def test_probe_routes_requested_one_to_actual_r_then_restores(self):
        unit=load_unit()
        base=unit.d.chain.base
        backends=(unit.d.chain.REFERENCE,*unit.d.chain.BACKENDS)
        graphs={name:[object()]*8 for name in backends}
        calls=[]
        def native(self,graph,repeats): calls.append(repeats); return float(repeats)
        def verify(torch,runner,mapping,*args):
            for graph in mapping.values(): runner.burst(graph,1)
            return [],{}
        runner=object.__new__(base.Replay)
        runner.streams=[object()]*8
        for replays in (1,8,32):
            unit.CONFIGURATION=copy.deepcopy(c.arm_configuration("D",3328,4096))
            unit.CONFIGURATION["replay_contract"]["replays_per_stream_per_burst"]=replays
            unit.QUALIFICATION_REPLAY_CHECKS.clear(); calls.clear()
            with patch.object(unit,"ORIGINAL_BURST",native), patch.object(base.Replay,"burst",native), patch.object(
                    unit,"ORIGINAL_VERIFY_OUTPUTS",verify),unit.d.row_count(3328):
                unit.qualification_outputs(None,runner,graphs,None,None,None)
                self.assertIs(base.Replay.burst,native)
            self.assertEqual(calls,[replays]*3)
            self.assertTrue(all(probe["requested_replays"]==1 and probe["executed_replays"]==replays
                and probe["normalized_rows"]==8*replays*32*3328 for probe in unit.QUALIFICATION_REPLAY_CHECKS))
        with patch.object(unit,"ORIGINAL_VERIFY_OUTPUTS",side_effect=RuntimeError("probe")):
            with self.assertRaises(RuntimeError): unit.qualification_outputs(None,runner,graphs,None,None,None)
            self.assertIs(base.Replay.burst,unit.ORIGINAL_BURST)

    def test_probe_contract_and_post_output_hash(self):
        for arm in c.PLAN["modes"]:
            result=qualified(arm)
            c.verify_configuration(result,arm,3328,4096,6400)
            result["qualification_replay_checks"][0]["post_graph_checks_sha256"]="0"*64
            with self.assertRaisesRegex(ValueError,"Qualification replay exercise"):
                c.verify_configuration(result,arm,3328,4096,6400)

    def test_canonical_qualifier_bytes_and_source_gate_before_decode(self):
        c.select_mode("D")
        campaign="f"*40
        controls={}
        record=dict(mode="D",campaign_revision=campaign,
                    controller_manifest_sha256=c.original.ev.sha(c.original.ev.canonical(controls)),
                    status="measured",result=fixture())
        data=c.original.ev.canonical(qualified())
        with patch.object(c,"campaign_sources",return_value=(campaign,controls,"",{},{})),patch.object(c,"OLD_VALIDATE") as core:
            c.validate(3328,4096,6401,record,data)
            self.assertIs(core.call_args.args[-1],data)
            self.assertEqual(core.call_args.args[2],6401)
        self.assertEqual(c.original.d.chain.base.BURST_REPLAYS,32)
        self.assertEqual(c.original.d.PERIOD,24)
        for mutation in ("configuration","flag"):
            wrong=qualified()
            if mutation=="configuration": wrong["configuration_contract"]["primary_cpu_scope"]["burst_instrumentation_included"]=True
            else: wrong["event_wait"]["end_event_requests"][0]["blocking"]=False
            with patch.object(c,"campaign_sources",return_value=(campaign,controls,"",{},{})),patch.object(c,"OLD_VALIDATE"):
                with self.assertRaises(ValueError): c.validate(3328,4096,6401,record,c.original.ev.canonical(wrong))
        with patch.object(c,"campaign_sources",return_value=(campaign,controls,"",{},{})),patch.object(
                c,"OLD_VALIDATE",side_effect=ValueError("source rejected")):
            with self.assertRaisesRegex(ValueError,"source rejected"):
                c.validate(3328,4096,6401,record,b"not json")


if __name__=="__main__": unittest.main()
