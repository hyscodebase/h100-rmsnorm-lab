"""INTERNAL finite CUDA context probe; only a supervised observer may launch it.

This source has not been GPU-qualified. It creates a fill workload, not an
RMSNorm benchmark, energy experiment, or generic PID translation mechanism.
"""
import argparse
import base64
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import select
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
PARENT_ENV = "GPU_CONTEXT_OBSERVER_PID"
NONCE_ENV = "GPU_CONTEXT_NONCE"
GPU_UUID = "GPU-db5027cb-57e9-388b-012f-f4fb5cb28c2c"
DRIVER = "550.144.03"
MAXIMUM_SECONDS = 300


def make_fill_kernel():
    """Compile only after all child guards; one persistent launch, int64 indices."""
    import triton
    import triton.language as language
    # Triton's source reader resolves this name through the function globals.
    globals()["_fill_tl"] = language
    @triton.jit
    def fill(output, value: _fill_tl.constexpr, count: _fill_tl.constexpr,
             BLOCK: _fill_tl.constexpr):
        lane = _fill_tl.arange(0, BLOCK).to(_fill_tl.int64)
        first = _fill_tl.program_id(0).to(_fill_tl.int64) * BLOCK + lane
        stride = _fill_tl.num_programs(0).to(_fill_tl.int64) * BLOCK
        for chunk in range(_fill_tl.cdiv(count, stride)):
            offset = first + chunk * stride
            _fill_tl.store(output + offset, value, offset < count)
    return triton, fill


def fill_codegen(kernel):
    artifacts = {}
    for kind in ("ptx", "cubin", "ttgir"):
        value = kernel.asm.get(kind)
        if value is None:continue
        data=value.encode() if isinstance(value,str) else bytes(value)
        artifacts[kind]=dict(sha256=hashlib.sha256(data).hexdigest(),size_bytes=len(data),
                             base64=base64.b64encode(data).decode("ascii"))
    if not {"ptx","cubin"}.issubset(artifacts):
        raise ValueError("Actual fill PTX and cubin must be retained")
    return dict(num_warps=getattr(kernel.metadata,"num_warps",None),
                n_regs=getattr(kernel,"n_regs",None),n_spills=getattr(kernel,"n_spills",None),artifacts=artifacts)


def process_identity(pid=None, *, nonce=None, proc_root=Path("/proc")):
    pid = os.getpid() if pid is None else pid
    base = proc_root / str(pid)
    status = base.joinpath("status").read_text()
    entries = [line.split(":", 1)[1].split() for line in status.splitlines() if line.startswith("NSpid:")]
    if len(entries) != 1 or not entries[0] or any(not x.isdecimal() for x in entries[0]):
        raise ValueError("Linux NSpid identity is unavailable")
    stat = base.joinpath("stat").read_text().rsplit(") ", 1)[1].split()
    return dict(local_pid=pid, nspid=[int(x) for x in entries[0]],
                pid_namespace_inode=base.joinpath("ns/pid").stat().st_ino,
                proc_starttime_ticks=int(stat[19]), nonce=nonce)


def establish_child_guard(nonce, *, gpu_lock):
    """Arm parent death and retain the inherited common lock before GPU imports."""
    parent, inherited = os.environ.get(PARENT_ENV, ""), os.environ.get(gpu_lock.INHERITED_FD, "")
    if (sys.platform != "linux" or not re.fullmatch(r"[a-f0-9]{32}", nonce or "")
            or os.environ.get(NONCE_ENV) != nonce or not parent.isdecimal() or int(parent) <= 1
            or not inherited.isdecimal() or os.getppid() != int(parent)):
        raise ValueError("CUDA child requires its exact nonce, inherited FD and live observer parent")
    expected = int(parent)
    gpu_lock.validate_fd(int(inherited), gpu_lock.lock_path())
    if os.getpgid(0) != os.getpgid(expected):
        raise ValueError("CUDA child must remain in the observer's supervised process group")
    libc = C.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [C.c_int, C.c_ulong, C.c_ulong, C.c_ulong, C.c_ulong]
    libc.prctl.restype = C.c_int
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0):
        raise OSError(C.get_errno(), "Cannot arm CUDA-child parent-death signal")
    if os.getppid() != expected:
        raise ValueError("Observer exited while child armed parent-death protection")
    validate_observer_ancestry(expected,gpu_lock=gpu_lock)
    held = gpu_lock.acquire().retain_until_process_exit()
    gpu_lock.assert_retained_for_runtime()
    return held


def validate_observer_ancestry(parent, *, gpu_lock, proc_root=Path('/proc')):
    """The private CUDA child belongs to the actual public supervisor chain."""
    outer=os.environ.get(gpu_lock.SUPERVISOR_PID,'')
    if not outer.isdecimal() or int(outer)<=1 or not gpu_lock._is_qualify_supervisor(int(outer)):
        raise ValueError('CUDA child requires its real public qualify ancestor')
    base=proc_root/str(parent)
    fields=[line.split(':',1)[1].strip() for line in (base/'status').read_text().splitlines() if line.startswith('PPid:')]
    arguments=[os.fsdecode(x) for x in (base/'cmdline').read_bytes().split(b'\0') if x]
    cwd=(base/'cwd').resolve(strict=True);expected=Path(__file__).with_name('cli.py').resolve()
    if fields!=[outer] or not any(arguments[i+1]=='_worker'
            and (Path(a) if Path(a).is_absolute() else cwd/a).resolve()==expected
            for i,a in enumerate(arguments[:-1]) if not a.startswith('-')):
        raise ValueError('CUDA child parent is not the source-pinned observer worker')


def graph_metadata(raw_graph, *, library=None):
    """Inspect exactly 64 serial kernel nodes using an already-loaded cudart."""
    if type(raw_graph) is not int or raw_graph <= 0:
        raise ValueError("Missing raw CUDA graph")
    if library is None:
        paths = {str(Path(line.split(maxsplit=5)[5]).resolve()) for line in Path("/proc/self/maps").read_text().splitlines()
                 if len(line.split(maxsplit=5)) == 6 and Path(line.split(maxsplit=5)[5]).name.startswith("libcudart.so.12")}
        if len(paths) != 1 or not getattr(os, "RTLD_NOLOAD", 0):
            raise ValueError("One already-mapped CUDA runtime with RTLD_NOLOAD is required")
        path = next(iter(paths))
        if "/stubs/" in path:
            raise ValueError("CUDA stub mapping is forbidden")
        library = C.CDLL(path, mode=os.RTLD_NOLOAD | getattr(os, "RTLD_NOW", 2))
    else:
        path = "CPU_TEST_CALLBACK_LIBRARY"
    ptr, size = C.c_void_p, C.c_size_t
    signatures = {"cudaGraphGetNodes": [ptr, C.POINTER(ptr), C.POINTER(size)],
        "cudaGraphNodeGetType": [ptr, C.POINTER(C.c_int)],
        "cudaGraphGetEdges": [ptr, C.POINTER(ptr), C.POINTER(ptr), C.POINTER(size)]}
    calls = []
    for name, types in signatures.items():
        getattr(library, name).argtypes, getattr(library, name).restype = types, C.c_int
    def invoke(name, *args):
        status = int(getattr(library, name)(*args)); calls.append(dict(function=name, status=status))
        if status:
            raise ValueError("CUDA graph query failed: " + name + " " + str(status))
    count = size(); invoke("cudaGraphGetNodes", ptr(raw_graph), None, C.byref(count))
    if count.value != 64:
        raise ValueError("Graph must contain exactly64 nodes")
    nodes = (ptr * 64)(); invoke("cudaGraphGetNodes", ptr(raw_graph), nodes, C.byref(count))
    if count.value != 64:
        raise ValueError("Graph changed during inspection")
    handles = [int(x or 0) for x in nodes]
    if len(set(handles)) != 64 or min(handles) <= 0:
        raise ValueError("Graph has invalid or duplicate handles")
    types = []
    for node in nodes:
        kind = C.c_int(-1); invoke("cudaGraphNodeGetType", ptr(node), C.byref(kind)); types.append(kind.value)
    edge_count = size(); invoke("cudaGraphGetEdges", ptr(raw_graph), None, None, C.byref(edge_count))
    if edge_count.value != 63:
        raise ValueError("Graph must contain exactly63 edges")
    left, right = (ptr * 63)(), (ptr * 63)()
    invoke("cudaGraphGetEdges", ptr(raw_graph), left, right, C.byref(edge_count))
    metadata = validate_graph(handles, types, [[int(a or 0), int(b or 0)] for a,b in zip(left,right)])
    if edge_count.value != 63:
        raise ValueError("Graph edges changed during inspection")
    return dict(metadata, api_calls=calls, cudart_path=path, helper_loaded_new_library=False)


def validate_graph(nodes, types, edges):
    if (len(nodes) != 64 or len(set(nodes)) != 64 or any(type(x) is not int or x <= 0 for x in nodes)
            or types != [0]*64 or len(edges) != 63):
        raise ValueError("Graph is not exactly64 unique kernel nodes")
    outgoing, incoming = {n:[] for n in nodes}, {n:0 for n in nodes}
    for a,b in edges:
        if a not in outgoing or b not in incoming or a == b or b in outgoing[a]:
            raise ValueError("Malformed graph edge")
        outgoing[a].append(b); incoming[b] += 1
    starts = [n for n in nodes if incoming[n] == 0]
    if len(starts) != 1 or any(x > 1 for x in incoming.values()) or any(len(x)>1 for x in outgoing.values()):
        raise ValueError("Graph is not a serial chain")
    visited, node = set(), starts[0]
    while node not in visited:
        visited.add(node)
        if not outgoing[node]: break
        node = outgoing[node][0]
    if len(visited) != 64 or outgoing[node]:
        raise ValueError("Graph is cyclic or disconnected")
    return dict(graph_node_count=64, edge_count=63, kernel_node_count=64, single_serial_chain=True,
                nodes=nodes, node_types=types, edges=edges)


def library_maps():
    records = {}
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or not fields[5].startswith("/") or ".so" not in fields[5]: continue
        if not Path(fields[5]).name.startswith(("libcuda.so", "libcudart.so", "libstdc++.so")): continue
        path = Path(fields[5])
        item = records.get(str(path))
        if item is None:
            item=dict(mapped_path=str(path),resolved_path=str(path.resolve()),maps_file_identities=[])
            try:
                stat=path.stat()
                item.update(size_bytes=stat.st_size,pathname_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    pathname_matches_maps_identity=True)
            except OSError as exc:
                item.update(pathname_matches_maps_identity=False,metadata_status="unavailable",metadata_error=str(exc))
            records[str(path)]=item
        item["maps_file_identities"].append(dict(device=fields[3],inode=fields[4]))
        if item["pathname_matches_maps_identity"]:
            stat=path.stat()
            item["pathname_matches_maps_identity"] &= int(fields[4]) == stat.st_ino and tuple(int(x,16) for x in fields[3].split(":")) == (os.major(stat.st_dev),os.minor(stat.st_dev))
        if "/stubs/" in str(path):raise ValueError("Mapped native library is a stub")
    drivers=[row for path,row in records.items() if Path(path).name.startswith("libcuda.so")]
    if len(drivers) != 1:
        raise ValueError("Exactly one actual mapped CUDA driver is required")
    import protocol as k
    driver=drivers[0]
    if (driver.get("pathname_matches_maps_identity") is not True
            or driver.get("pathname_file_sha256") != k.RUNTIME_DRIVER_SHA256
            or driver.get("size_bytes") != k.RUNTIME_DRIVER_SIZE):
        raise ValueError("Mapped CUDA driver backing-file identity differs")
    return list(records.values())


def send(value):
    print(json.dumps(value,sort_keys=True,allow_nan=False),flush=True)


def canary_indices(count,grid):
    points={0,1,65535,65536,65537,count//2,count-1}
    for boundary in (1<<31,1<<32,grid*65536):
        points.update((boundary-1,boundary,boundary+1))
    return sorted(x for x in points if 0<=x<count)


def check_canary(buffer,indices,fill):
    values=buffer[indices].cpu().tolist()
    return dict(indices=indices,expected=fill,observed=values,
                valid=values==[fill]*len(indices),
                scope="Selected scalar positions including 2^31/2^32 and block/stride boundaries; not a full-buffer hash")


def receive(expected, nonce, deadline):
    remaining = deadline-time.monotonic()
    if remaining <= 0 or not select.select([sys.stdin],[],[],remaining)[0]:
        raise TimeoutError("CUDA child timed out waiting for observer")
    value = json.loads(sys.stdin.buffer.readline(4097))
    if value != dict(command=expected,nonce=nonce):
        raise ValueError("Unexpected observer command or nonce")


def run(args, plan):
    import protocol as k
    import gpu_lock
    k.require_registered(plan)
    k.validate_child_source_gate(plan,args.source_pin)
    establish_child_guard(args.nonce,gpu_lock=gpu_lock)
    if args.allocation_bytes not in (24*(1<<30),48*(1<<30),72*(1<<30)):
        raise ValueError("Unregistered allocation")
    deadline = time.monotonic()+MAXIMUM_SECONDS
    import torch
    if (str(torch.__version__) != "2.14.0+cu126" or torch.version.cuda != "12.6"
            or platform.python_version() != "3.12.16" or not torch.cuda.is_available() or torch.cuda.device_count()!=1):
        raise ValueError("CUDA child differs from the pinned single-H100 stack")
    props = torch.cuda.get_device_properties(0)
    triton,fill_kernel=make_fill_kernel()
    if triton.__version__!="3.8.0":raise ValueError("Actual Triton version differs")
    query = subprocess.run(["nvidia-smi","-i",GPU_UUID,"--query-gpu=uuid,driver_version","--format=csv,noheader,nounits"],check=True,capture_output=True,text=True,timeout=5)
    if query.stdout.strip() != GPU_UUID+", "+DRIVER or (props.major,props.minor)!=(9,0):
        raise ValueError("Actual child GPU/driver differs")
    free,total = torch.cuda.mem_get_info()
    if free < args.allocation_bytes+4*(1<<30):
        raise ValueError("Insufficient actual free VRAM; no allocation shrink")
    with torch.inference_mode():
        buffer = torch.empty((args.allocation_bytes,),dtype=torch.uint8,device="cuda")
        fill = int(args.nonce[:2],16)
        grid=int(props.multi_processor_count)*8
        compiled=fill_kernel[(grid,)](buffer,fill,args.allocation_bytes,BLOCK=65536,num_warps=8)
        torch.cuda.synchronize()
        stream = torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph,stream=stream):
            for _ in range(64): fill_kernel[(grid,)](buffer,fill,args.allocation_bytes,BLOCK=65536,num_warps=8)
        metadata=graph_metadata(int(graph.raw_cuda_graph()));graph.instantiate()
        stream.synchronize()
        if torch.cuda.mem_get_info()[0] < 4*(1<<30):raise ValueError("Post-capture free VRAM is below4GiB")
        indices=canary_indices(args.allocation_bytes,grid)
        initial_canary=check_canary(buffer,indices,fill)
        if not initial_canary["valid"]:raise ValueError("Initial 64-bit fill canary failed")
        identity=process_identity(nonce=args.nonce)
        ready=dict(kind="ready",**identity,observer_parent_pid=os.getppid(),gpu_uuid=GPU_UUID,driver=DRIVER,
            environment=dict(torch=str(torch.__version__),torch_cuda=torch.version.cuda,triton=triton.__version__,python=platform.python_version(),compute_capability=[props.major,props.minor],device_count=1),
            memory=dict(allocation_bytes=args.allocation_bytes,allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved(),free_bytes=torch.cuda.mem_get_info()[0],total_bytes=total),
            graph_node_count=64,graph=metadata,native_library_maps=library_maps(),
            fill_launch=dict(grid=grid,actual_sm_count=int(props.multi_processor_count),block_elements=65536,num_warps=8,index_dtype="int64",persistent_grid_stride=True),
            fill_codegen=fill_codegen(compiled),initialization=dict(fill_launches=1,logical_bytes_written=args.allocation_bytes,
                device_sync=True,canary=initial_canary),capture=dict(recorded_fill_nodes=64,executed_graph_replays_before_GO=0,
                scope="Captured nodes only; graph capture does not add replay work to the4096-fill window"))
        send(ready);receive("GO",args.nonce,deadline)
        start=time.perf_counter_ns();send(dict(kind="started",nonce=args.nonce,local_pid=os.getpid(),work_start_ns=start))
        with torch.cuda.stream(stream):
            for _ in range(64): graph.replay()
        stream.synchronize();end=time.perf_counter_ns()
        canary=check_canary(buffer,indices,fill);valid=canary["valid"]
        send(dict(kind="done",nonce=args.nonce,local_pid=os.getpid(),graph_node_count=64,graph_replays=64,fill_nodes=4096,
            allocation_bytes=args.allocation_bytes,logical_bytes_written=args.allocation_bytes*4096,device_sync=True,
            canary_valid=valid,canary=canary,logical_bytes_scope="Modeled uint8 fill writes; not measured physical DRAM traffic",
            work_start_ns=start,work_end_ns=end,wall_seconds=(end-start)/1e9))
        receive("RELEASE",args.nonce,deadline)
        send(dict(kind="released",nonce=args.nonce,local_pid=os.getpid()))
    return 0


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-pin",type=Path,required=True);parser.add_argument("--nonce",required=True)
    parser.add_argument("--allocation-bytes",type=int,required=True);args=parser.parse_args(argv)
    try:
        import protocol as k
        plan=k.load_plan();k.require_registered(plan)
        return run(args,plan)
    except Exception as exc:
        send(dict(kind="error",type=type(exc).__name__,message=str(exc),nonce=args.nonce))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
