"""INTERNAL NVML-only observer for three sequential supervised CUDA children.

The observer never imports Torch. Every child remains in its process group and
retains the same GPU-lock open-file description until OS process teardown.
"""
import json
import base64
import hashlib
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import time
import uuid

import protocol as k
import gpu_lock

GIB = 1 << 30
GAP_NS = 500_000_000
ALLOCATIONS = (24*GIB,48*GIB,72*GIB)
CHILD_SECONDS = 300
GPU_UUID = "GPU-db5027cb-57e9-388b-012f-f4fb5cb28c2c"
DRIVER = "550.144.03"
MAX_LOG = 2*1024*1024


class Inconclusive(RuntimeError):
    pass


class Channel:
    """Bounded nonblocking stdout/stderr drain; no blocking readline on a child."""
    def __init__(self, process, context):
        self.process,self.context=process,context
        self.pending=bytearray();self.messages=[]
        self.fds={process.stdout.fileno():"stdout",process.stderr.fileno():"stderr"}
        self.raw={"stdout":bytearray(),"stderr":bytearray()}
        for fd in self.fds: os.set_blocking(fd,False)

    def poll(self, timeout=0):
        if not self.fds:return
        ready=select.select(list(self.fds),[],[],max(0,timeout))[0]
        for fd in ready:
            data=os.read(fd,65536);name=self.fds[fd]
            if not data:
                del self.fds[fd];continue
            self.raw[name].extend(data)
            self.context["child_"+name]=self.raw[name].decode("utf-8","replace")
            if len(self.raw[name])>MAX_LOG:
                raise Inconclusive("Child log exceeded the finite 2 MiB bound")
            if name=="stdout":
                self.pending.extend(data)
                while b"\n" in self.pending:
                    line,_,rest=self.pending.partition(b"\n");self.pending=bytearray(rest)
                    value=json.loads(line)
                    if not isinstance(value,dict):raise Inconclusive("Malformed child JSON message")
                    self.messages.append(value)

    def next(self, deadline):
        while not self.messages:
            remaining=deadline-time.monotonic()
            if remaining<=0:raise Inconclusive("CUDA child reached its finite300-second deadline")
            self.poll(min(.1,remaining))
            if self.process.poll() is not None and not self.messages:
                self.poll(0)
                if not self.messages:raise Inconclusive("CUDA child exited before the expected lifecycle message")
        return self.messages.pop(0)

    def command(self,name,nonce):
        self.process.stdin.write((json.dumps(dict(command=name,nonce=nonce),sort_keys=True)+"\n").encode())
        self.process.stdin.flush()


def terminate_and_wait(process, *, timeout=10):
    """Never kill the observer group from inside it; the public supervisor owns that."""
    killed=False
    if process.poll() is None:
        process.kill();killed=True
    try:
        code=process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill();code=process.wait(timeout=timeout)
    finished=time.perf_counter_ns()
    return dict(waited=True,returncode=code,killed_for_cleanup=killed,
                finished_perf_counter_ns=finished,finished_ns=finished)


def _shared_fd():
    for fd in sorted(gpu_lock._PROCESS_LIFETIME_FDS):
        try:
            gpu_lock.validate_fd(fd,gpu_lock.lock_path())
            return fd
        except (OSError,ValueError):pass
    raise ValueError("Observer has no retained validated common GPU-lock FD")


def _sample(observer, destination, checkpoint, *, previous=None):
    if previous is not None:
        delay=(previous["perf_counter_ns"]+GAP_NS-time.perf_counter_ns())/1e9
        if delay>0:time.sleep(delay)
    sample=observer.sample();destination.append(sample);checkpoint()
    if sample.get("status")!="valid":raise Inconclusive("NVML scalar or direct process inventory unavailable")
    if sample.get("gpu_uuid")!=GPU_UUID or sample.get("driver")!=DRIVER:
        raise Inconclusive("Observed GPU UUID/driver changed")
    return sample


def _stable(observer,destination,checkpoint,*,owner,allocation):
    from nvml_observer import require_inventory
    for _ in range(3):
        sample=_sample(observer,destination,checkpoint,previous=destination[-1] if destination else None)
        try:actual=require_inventory(sample,owner=owner,allocation_bytes=allocation)
        except ValueError as exc:raise Inconclusive(str(exc)) from exc
        owner=actual
    return owner


def _empty(observer,destination,checkpoint,*,baseline=None,owner=None,deadline=None,polls=None):
    from nvml_observer import require_inventory
    previous=None
    while len(destination)<2:
        if deadline is not None and time.monotonic()>=deadline:
            raise Inconclusive("Device context/memory did not restore within15 seconds")
        sample=_sample(observer,polls if polls is not None else destination,checkpoint,previous=previous)
        previous=sample
        if deadline is not None and time.monotonic()>deadline:
            raise Inconclusive("Device context/memory recovery query exceeded15 seconds")
        rows=sample.get("processes",[])
        if rows:
            if owner is not None and len(rows)==1 and (rows[0].get("pid"),rows[0].get("process_name"))==tuple(owner):
                destination.clear();continue
            raise Inconclusive("Unexpected process before/after the controlled context")
        try:require_inventory(sample,empty=True)
        except ValueError as exc:raise Inconclusive(str(exc)) from exc
        used=sample.get("resource",{}).get("memory_used_bytes")
        if type(used) is not int or (baseline is not None and abs(used-baseline)>GIB):
            if deadline is None:raise Inconclusive("Baseline device memory is unavailable or unstable")
            destination.clear();continue
        if polls is not None:destination.append(sample)
    return destination


def _ready(message,launch,allocation):
    if message.get("kind")!="ready" or any(message.get(name)!=value for name,value in launch.items()):
        raise Inconclusive("Child READY identity differs from observer /proc launch identity")
    if (message.get("gpu_uuid")!=GPU_UUID or message.get("driver")!=DRIVER
            or message.get("memory",{}).get("allocation_bytes")!=allocation
            or message.get("graph_node_count")!=64):
        raise Inconclusive("Child GPU, allocation or graph identity differs")
    from cuda_child import validate_graph
    graph=message.get("graph",{})
    rebuilt=validate_graph(graph.get("nodes",[]),graph.get("node_types",[]),graph.get("edges",[]))
    if any(graph.get(n)!=rebuilt[n] for n in ("graph_node_count","edge_count","kernel_node_count","single_serial_chain")):
        raise Inconclusive("Child captured graph metadata differs")
    if any(row.get("status")!=0 for row in graph.get("api_calls",[])):
        raise Inconclusive("Child captured graph API failed")
    try:k.validate_ready_evidence(message, allocation)
    except (ValueError, KeyError, TypeError) as exc:raise Inconclusive(str(exc)) from exc


def _persist_codegen(ready,args,context,artifacts):
    directory=Path(args.output).resolve().parent/(Path(args.output).stem+"-artifacts")
    directory.mkdir(exist_ok=True)
    if directory.is_symlink():raise ValueError("Artifact directory must not be a symlink")
    entries=ready.get("fill_codegen",{}).get("artifacts",{})
    if not {"ptx","cubin"}.issubset(entries):raise Inconclusive("Fill binary/PTX evidence is missing")
    for kind,entry in entries.items():
        if kind not in ("ptx","cubin","ttgir"):raise ValueError("Unexpected compiled artifact kind")
        data=base64.b64decode(entry["base64"],validate=True);digest=hashlib.sha256(data).hexdigest()
        if not 0<len(data)<=16*(1<<20) or digest!=entry["sha256"] or len(data)!=entry["size_bytes"]:
            raise ValueError("Actual fill compiled artifact bytes differ from metadata")
        name="context%d-fill-%s.%s"%(context["index"],digest,kind);path=directory/name
        if path.exists():
            if path.is_symlink() or path.read_bytes()!=data:raise ValueError("Existing compiled artifact differs")
        else:
            with tempfile.NamedTemporaryFile(dir=directory,prefix=".artifact-",delete=False) as stream:
                temporary=Path(stream.name);stream.write(data);stream.flush();os.fsync(stream.fileno())
            os.replace(temporary,path)
            fd=os.open(directory,os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(fd)
            finally:os.close(fd)
        descriptor=dict(path=str(path),sha256=digest,size_bytes=len(data))
        context.setdefault("artifacts",{})[name]=descriptor;artifacts[name]=descriptor


def _context(observer,args,context,checkpoint,baseline,*,spawn=subprocess.Popen,artifacts=None):
    from cuda_child import process_identity,PARENT_ENV,NONCE_ENV
    from nvml_observer import require_inventory
    nonce,allocation=context["nonce"],context["allocation_bytes"]
    fd=_shared_fd();environment=dict(os.environ)
    environment.update({gpu_lock.INHERITED_FD:str(fd),PARENT_ENV:str(os.getpid()),NONCE_ENV:nonce})
    command=[sys.executable,str(Path(__file__).with_name("cuda_child.py")),"--source-pin",str(Path(args.source_pin).resolve()),
             "--nonce",nonce,"--allocation-bytes",str(allocation)]
    context.update(command=command,observer_parent_pid=os.getpid(),spawn_started_perf_counter_ns=time.perf_counter_ns())
    child=None;channel=None;deadline=time.monotonic()+CHILD_SECONDS
    try:
        child=spawn(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                    env=environment,pass_fds=(fd,),close_fds=True,start_new_session=False)
        context["spawn_pid"]=child.pid
        context["launch_identity"]=process_identity(child.pid,nonce=nonce)
        checkpoint();channel=Channel(child,context)
        ready=channel.next(deadline);context["ready"]=ready;checkpoint()
        _ready(ready,context["launch_identity"],allocation)
        _persist_codegen(ready,args,context,{} if artifacts is None else artifacts);checkpoint()
        pre=context.setdefault("pre_samples",[])
        owner=_stable(observer,pre,checkpoint,owner=None,allocation=allocation)
        context["reported_owner"]=dict(pid=owner[0],process_name=owner[1]);checkpoint()
        channel.command("GO",nonce);context["go_sent"]=True
        started=channel.next(deadline);context["child_started"]=started;checkpoint()
        if started.get("kind")!="started" or started.get("nonce")!=nonce or started.get("local_pid")!=child.pid:
            raise Inconclusive("Missing nonce-bound child work start")
        # Preserve polling points which race with DONE, then classify only
        # complete query envelopes inside the child's reported work bounds.
        during=context.setdefault("during_poll_samples",[])
        while True:
            channel.poll(0)
            if channel.messages:break
            if time.monotonic()>=deadline:raise Inconclusive("CUDA child exceeded its finite deadline during work")
            sample=_sample(observer,during,checkpoint,previous=during[-1] if during else None)
            try:require_inventory(sample,owner=owner,allocation_bytes=allocation)
            except ValueError as exc:raise Inconclusive(str(exc)) from exc
        done=channel.next(deadline);context["child_done"]=done;checkpoint()
        if (done.get("kind")!="done" or done.get("nonce")!=nonce or done.get("local_pid")!=child.pid
                or done.get("graph_node_count")!=64 or done.get("graph_replays")!=64 or done.get("fill_nodes")!=4096
                or done.get("allocation_bytes")!=allocation or done.get("logical_bytes_written")!=allocation*4096
                or done.get("device_sync") is not True or done.get("canary_valid") is not True):
            raise Inconclusive("Child fixed work or selected-canary qualification failed")
        work_start,work_end=done.get("work_start_ns"),done.get("work_end_ns")
        actual=[s for s in during if type(work_start) is int and type(work_end) is int
                and work_start<=s["query_start_ns"]<=s["query_end_ns"]<=work_end]
        context["during_samples"]=actual
        if len(actual)<3:raise Inconclusive("Fewer than3 complete resource query points inside known child work")
        post=context.setdefault("post_samples",[])
        _stable(observer,post,checkpoint,owner=owner,allocation=allocation)
        channel.command("RELEASE",nonce);context["release_sent"]=True;checkpoint()
        released=channel.next(deadline);context["child_released"]=released;checkpoint()
        if released.get("kind")!="released" or released.get("nonce")!=nonce:
            raise Inconclusive("Child RELEASE acknowledgement differs")
        code=child.wait(timeout=max(.001,deadline-time.monotonic()));finished=time.perf_counter_ns()
        context["exit"]=dict(waited=True,returncode=code,finished_ns=finished,
            finished_perf_counter_ns=finished,killed_for_cleanup=False)
        channel.poll(0);checkpoint()
        if context["exit"]["returncode"]!=0:raise Inconclusive("Child did not exit cleanly after RELEASE")
        context["after_empty_samples"]=[];context["exit_inventory_polls"]=[]
        restore_start=time.monotonic();elapsed_since_exit=(time.perf_counter_ns()-finished)/1e9
        context["restore_started_perf_counter_ns"]=time.perf_counter_ns()
        _empty(observer,context["after_empty_samples"],checkpoint,baseline=baseline,owner=owner,
            deadline=restore_start+max(0,15-elapsed_since_exit),polls=context["exit_inventory_polls"])
        context["memory_restored"]=True;context["restore_seconds"]=(time.perf_counter_ns()-finished)/1e9;checkpoint()
    finally:
        if child is not None:
            if child.poll() is None or "exit" not in context:
                context["exit"]=terminate_and_wait(child)
            if channel is not None:
                try:channel.poll(0)
                except Exception as exc:context["log_drain_error"]=str(exc)
            for pipe in (child.stdin,child.stdout,child.stderr):
                if pipe is not None:pipe.close()
            checkpoint()


def run_prepared(plan,prepared,args,record,checkpoint):
    k.require_prepared(prepared,plan)
    gpu_lock.assert_supervised_worker();gpu_lock.assert_retained_for_runtime()
    from nvml_observer import Observer
    observer=None
    record.setdefault("contexts",[])
    record.update(schema_version=1,gpu_uuid=GPU_UUID,driver=DRIVER)
    record["scope"]="Behavioral ownership of three controlled CUDA context lifecycles; not generic PID translation or energy savings"
    try:
        try:observer=Observer(GPU_UUID,DRIVER)
        except Exception as exc:raise Inconclusive("NVML observer unavailable: "+str(exc)) from exc
        record["observer_runtime_imports"]={name:name in sys.modules for name in ("torch","triton")}
        if any(record["observer_runtime_imports"].values()):raise Inconclusive("Observer imported a GPU runtime")
        record["before_empty_samples"]=[]
        _empty(observer,record["before_empty_samples"],checkpoint)
        baseline=record["before_empty_samples"][0]["resource"]["memory_used_bytes"]
        if abs(record["before_empty_samples"][1]["resource"]["memory_used_bytes"]-baseline)>GIB:
            raise Inconclusive("Initial empty-inventory baseline is not stable within1GiB")
        if any(s["resource"].get("memory_free_bytes",0)<plan["sampling"]["minimum_free_bytes_before_first_allocation"]
               for s in record["before_empty_samples"]):
            raise Inconclusive("Initial free VRAM cannot fit the frozen maximum allocation and reserve")
        record["baseline_device_memory_used_bytes"]=baseline;checkpoint()
        before=record["before_empty_samples"]
        for index,allocation in enumerate(ALLOCATIONS):
            context=dict(index=index,allocation_bytes=allocation,nonce=uuid.uuid4().hex,before_empty_samples=before,
                         pre_samples=[],during_samples=[],post_samples=[],release_sent=False,memory_restored=False)
            record["contexts"].append(context);checkpoint()
            _context(observer,args,context,checkpoint,baseline,artifacts=record.setdefault("artifacts",{}))
            before=context["after_empty_samples"]
            owners=[c["reported_owner"]["pid"] for c in record["contexts"]]
            if len(set(owners))!=len(owners):raise Inconclusive("Reported GPU context PID reused across contexts")
            if len(record["contexts"])>1:
                current=context["pre_samples"][0]["processes"][0]["used_gpu_memory_bytes"]
                prior=record["contexts"][-2]["pre_samples"][0]["processes"][0]["used_gpu_memory_bytes"]
                if current-prior<20*GIB:raise Inconclusive("Reported GPU process-memory step is below20GiB")
        record["observer_runtime_imports"]={name:name in sys.modules for name in ("torch","triton")}
        if any(record["observer_runtime_imports"].values()):raise Inconclusive("Observer imported a GPU runtime")
        record.update(status="qualified",gate_passed=True)
        checkpoint()
    except (Inconclusive,OSError,subprocess.SubprocessError) as exc:
        record.update(status="inconclusive",gate_passed=False,inconclusive_reason=type(exc).__name__+": "+str(exc))
        checkpoint()
    finally:
        if observer is not None:
            try:observer.close()
            except Exception as exc:record["observer_close_error"]=dict(type=type(exc).__name__,message=str(exc))
        checkpoint()
