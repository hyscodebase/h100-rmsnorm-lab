"""INTERNAL reset-plus-normalization runtime; import-safe on a CPU-only host.

No Torch/Triton/CUDA imports occur until the sealed protocol capability and
supervised shared lock have been checked. This prospective source has no native execution proof; registration remains false.
"""
import ctypes as C
import math
from pathlib import Path
import statistics
import threading
import time

import protocol
import gpu_lock
import graph_metadata
import contract as rows_contract
import reset_views

ELEMENTS = 2048 * 4096
TEMP_LIMIT = 64 * (1 << 20)
PERIOD_LIMIT_SECONDS = 180


def derive_work(conditions):
    return rows_contract.calibrate(conditions)


def logical_work(bursts, replays=8, pairs=1152, rows=2048, width=4096):
    if any(type(v) is not int or v <= 0 for v in (bursts, replays, pairs, rows, width)):
        raise ValueError("Work counts must be positive integers")
    calls = bursts * replays * pairs
    return dict(replay_bursts=bursts, graph_replays=bursts * replays, reset_calls=calls,
                norm_calls=calls, normalized_rows=calls * rows,
                modeled_xr_bytes=calls * rows * width * 16,
                traffic_scope="16 modeled X/R bytes per element; weights/cache/extra C rereads excluded; not measured HBM traffic")


class NvmlSampler:
    """Optional, period-bounded one-second ctypes observations, never kernel counters."""
    class Utilization(C.Structure):
        _fields_ = [("gpu", C.c_uint), ("memory", C.c_uint)]
    class Memory(C.Structure):
        _fields_ = [("total", C.c_ulonglong), ("free", C.c_ulonglong), ("used", C.c_ulonglong)]

    def __init__(self, uuid):
        self.samples, self.reason = [], None
        self.stop_event, self.thread = threading.Event(), None
        self.lib, self.handle = None, C.c_void_p()
        try:
            self.lib = C.CDLL("libnvidia-ml.so.1")
            init = self.fn("nvmlInit_v2")
            code = init()
            if code:
                raise RuntimeError("nvmlInit_v2 status " + str(code))
            code = self.fn("nvmlDeviceGetHandleByUUID", C.c_char_p, C.POINTER(C.c_void_p))(uuid.encode(), C.byref(self.handle))
            if code:
                raise RuntimeError("nvmlDeviceGetHandleByUUID status " + str(code))
        except (OSError, AttributeError, RuntimeError) as exc:
            self.reason = type(exc).__name__ + ": " + str(exc)

    def fn(self, name, *arguments):
        function = getattr(self.lib, name)
        function.argtypes, function.restype = list(arguments), C.c_int
        return function

    def read(self, scheduled):
        row = dict(monotonic_seconds=time.perf_counter(), unix_time_seconds=time.time(),
                   scheduled_monotonic_seconds=scheduled,
                   status="valid", errors={}, function_statuses={})
        def get(name, value, *enums):
            try:
                function = self.fn(name, C.c_void_p, *([C.c_uint] * len(enums)), C.POINTER(type(value)))
                status = int(function(self.handle, *enums, C.byref(value)))
                row["function_statuses"][name] = status
                if status:
                    row["errors"][name] = "NVML status " + str(status)
                    return None
                return value
            except (AttributeError, OSError) as exc:
                row["errors"][name] = type(exc).__name__ + ": " + str(exc)
                return None
        util = get("nvmlDeviceGetUtilizationRates", self.Utilization())
        memory = get("nvmlDeviceGetMemoryInfo", self.Memory())
        power = get("nvmlDeviceGetPowerUsage", C.c_uint())
        temperature = get("nvmlDeviceGetTemperature", C.c_uint(), 0)
        clock = get("nvmlDeviceGetClockInfo", C.c_uint(), 1)
        row.update(utilization_percent=float(util.gpu) if util is not None else None,
                   memory_utilization_percent=float(util.memory) if util is not None else None,
                   memory_used_bytes=int(memory.used) if memory is not None else None,
                   memory_total_bytes=int(memory.total) if memory is not None else None,
                   memory_free_bytes=int(memory.free) if memory is not None else None,
                   power_watts=power.value / 1000.0 if power is not None else None,
                   temperature_c=float(temperature.value) if temperature is not None else None,
                   sm_clock_mhz=float(clock.value) if clock is not None else None,
                   query_end_monotonic_seconds=time.perf_counter())
        required = ("utilization_percent", "power_watts", "memory_used_bytes", "temperature_c")
        if any(row[name] is None or not math.isfinite(row[name]) or row[name] < 0 for name in required):
            row["status"] = "partial"
        if row["utilization_percent"] is not None and row["utilization_percent"] > 100:
            row["status"] = "partial"
            row["errors"]["utilization_percent"] = "outside [0,100]"
        return row

    def start(self):
        if self.reason:
            return
        def loop():
            scheduled = time.perf_counter()
            while not self.stop_event.is_set() and len(self.samples) < 512:
                try:
                    self.samples.append(self.read(scheduled))
                except Exception as exc:
                    self.samples.append(dict(status="error", monotonic_seconds=time.perf_counter(), unix_time_seconds=time.time(),
                                             error=type(exc).__name__ + ": " + str(exc)))
                scheduled += 1.0
                self.stop_event.wait(max(0.0, scheduled - time.perf_counter()))
        self.thread = threading.Thread(target=loop, name="period-nvml", daemon=True)
        self.thread.start()

    def finish(self, start, end):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=2)
        if self.thread and self.thread.is_alive():
            self.reason = "NVML reader did not stop within two seconds; samples are partial"
        if self.lib is not None and not (self.thread and self.thread.is_alive()):
            try:
                self.fn("nvmlShutdown")()
            except (AttributeError, OSError):
                pass
        snapshot = list(self.samples)
        samples = [row for row in snapshot if start <= row["monotonic_seconds"] <= end]
        if not samples:
            return dict(status="unavailable", reason=self.reason or "No NVML observation within the measured period",
                        samples=[], out_of_window_samples=snapshot, coverage_complete=False, interval_seconds=1)
        timestamps = [row["monotonic_seconds"] for row in samples]
        complete = (not self.reason and all(row["status"] == "valid" for row in samples)
                    and timestamps[0] - start <= 1.5 and end - timestamps[-1] <= 1.5
                    and all(right - left <= 1.5 for left, right in zip(timestamps, timestamps[1:])))
        return dict(status="recorded", interval_seconds=1, samples=samples, sample_count=len(samples),
                    valid_count=sum(row["status"] == "valid" for row in samples), coverage_complete=bool(complete),
                    error=self.reason, period_start_monotonic_seconds=start, period_end_monotonic_seconds=end,
                    scope="One-second NVML polling during this measured period; rolling device observations, not independent hardware-counter samples")


def _codegen(kernel):
    """Preserve bounded actual artifacts without applying q2's candidate gate to reset8."""
    payloads,unavailable = {},{}
    for name in ("ptx","cubin","sass","ttgir"):
        try:
            value = kernel.asm.get(name)
        except Exception as exc:
            if name in ("ptx","cubin"): raise
            unavailable[name] = type(exc).__name__+": "+str(exc)[:300]
            continue
        if value is not None:
            data = value.encode() if isinstance(value,str) else bytes(value)
            if len(data) > 16*(1<<20):
                raise RuntimeError("Compiled artifact exceeds bounded transport size")
            payloads[name] = data
    if not {"ptx","cubin"}.issubset(payloads):
        raise RuntimeError("Actual PTX and cubin are required")
    metadata = dict(num_warps=int(kernel.metadata.num_warps),
                    artifact_sha256={n:protocol.sha(v) for n,v in payloads.items()},unavailable=unavailable)
    for name in ("n_regs","n_spills"):
        value = getattr(kernel,name,None)
        if value is not None: metadata[name] = int(value)
    return metadata,payloads


def _save_codegen(q, kernel, label, artifacts, *, candidate=False, expected_identity=None):
    metadata, payloads = _codegen(kernel)
    if candidate:
        if not isinstance(expected_identity,dict):
            raise ValueError("An actual qualified two-warp or four-warp identity is required")
        if expected_identity["num_warps"] not in (2,4):
            raise RuntimeError("Unregistered packing identity")
        actual = dict(num_warps=metadata["num_warps"],n_regs=metadata.get("n_regs"),n_spills=metadata.get("n_spills"),
                      artifact_sha256={n:metadata["artifact_sha256"][n] for n in ("ptx","cubin")})
        if actual != expected_identity:
            raise RuntimeError("Candidate compiled identity/resources differ from the future positive two-warp qualification: "+str(actual))
    elif metadata["num_warps"] != 8:
        raise RuntimeError("Unchanged reset kernel must compile with eight warps")
    binary = metadata["artifact_sha256"]["cubin"]
    for kind, data in payloads.items():
        if metadata["artifact_sha256"].get(kind) != protocol.sha(data):
            raise RuntimeError("Compiled artifact bytes disagree with code-generation metadata")
        name = label + "-" + binary + "-" + protocol.sha(data) + "." + kind
        if name in artifacts and artifacts[name] != data:
            raise RuntimeError("Compiled artifact bytes changed under the same name")
        artifacts[name] = data
    return metadata


def _memory(torch):
    free, total = torch.cuda.mem_get_info()
    return dict(free_bytes=int(free), total_bytes=int(total), allocated_bytes=int(torch.cuda.memory_allocated()),
                reserved_bytes=int(torch.cuda.memory_reserved()), allocator_peak_bytes=int(torch.cuda.max_memory_allocated()))


def _pointers(state):
    tensors = {**state["pools"], "source_x": state["src_x"], "source_r": state["src_r"],
               "weight": state["weight"], "reference_x": state["ref_x"], "reference_r": state["ref_r"]}
    result, spans = {}, []
    for name, tensor in tensors.items():
        pointer, count = int(tensor.data_ptr()), int(tensor.numel()) * tensor.element_size()
        if pointer % 16 or any(pointer < hi and lo < pointer + count for lo, hi in spans):
            raise RuntimeError("Aliased or unaligned source/output/reference storage")
        spans.append((pointer, pointer + count))
        result[name] = dict(pointer=pointer, numel=int(tensor.numel()), shape=list(tensor.shape), stride=list(tensor.stride()))
    return result


def _hash_sources(q, torch, state):
    return {name: q.tensor_sha(torch, state[name]) for name in ("src_x", "src_r", "weight")}


def _compare_tensor(torch, observed, expected):
    # A full slot is16MiB BF16. Error path holds an8MiB mask plus32MiB int32
    # argmax input, never the potentially128MiB int64 .nonzero() indices.
    difference = observed.view(torch.int16) != expected.view(torch.int16)
    count = int(difference.sum(dtype=torch.int32).item())
    first = None
    if count:
        index = int(difference.reshape(-1).to(torch.int32).argmax().item())
        row, column = divmod(index, 4096)
        first = dict(row=row, column=column,
                     observed_bits=int(observed.view(torch.int16).reshape(-1)[index].item()) & 65535,
                     expected_bits=int(expected.view(torch.int16).reshape(-1)[index].item()) & 65535)
    del difference
    return count, first


def _validate(torch, q, operator, state, pool, stream):
    pointer_snapshot = _pointers(state)
    source_hashes = _hash_sources(q, torch, state)
    if pointer_snapshot != state["pointer_identity"] or source_hashes != state["source_hashes"]:
        raise RuntimeError("Immutable sources/weight or storage pointers changed")
    with torch.cuda.stream(stream):
        state["ref_x"].copy_(state["src_x"])
        state["ref_r"].copy_(state["src_r"])
        operator(state["ref_x"], state["ref_r"], state["weight"], 1e-6)
    stream.synchronize()
    previous_peak = int(torch.cuda.max_memory_allocated())
    state["max_recorded_allocated_bytes"] = max(state["max_recorded_allocated_bytes"], previous_peak)
    torch.cuda.reset_peak_memory_stats()
    baseline = int(torch.cuda.memory_allocated())
    results, exact = {}, True
    for backend in ("A", "B"):
        result = dict(slots_checked=pool, normalized_output_mismatches=[], updated_residual_mismatches=[], first_differences=[])
        for slot in range(pool):
            x, residual = state["views"][backend][slot]
            q.buffer_contract(torch, (x, residual, state["weight"]), 2048, 4096)
            for label, observed, reference in (("normalized_output", x, state["ref_x"]), ("updated_residual", residual, state["ref_r"])):
                count, first = _compare_tensor(torch, observed, reference)
                result[label + "_mismatches"].append(count)
                if count:
                    exact = False
                    result["first_differences"].append(dict(slot=slot, output=label, count=count, first=first))
        results[backend] = result
    peak = int(torch.cuda.max_memory_allocated())
    temporary = max(0, peak - baseline)
    state["max_recorded_allocated_bytes"] = max(state["max_recorded_allocated_bytes"], peak)
    if temporary > TEMP_LIMIT:
        raise RuntimeError("Exactness comparison temporary allocation exceeded64MiB")
    if _pointers(state) != pointer_snapshot or _hash_sources(q, torch, state) != source_hashes:
        raise RuntimeError("Validation changed immutable source/weight/pointers")
    return dict(active_pool_outputs_bit_exact=exact, reference_outputs_bit_exact=exact,
                source_hashes_stable=True, source_pointers_stable=True, source_hashes=source_hashes,
                reference_output_sha256=[q.tensor_sha(torch, state["ref_x"]), q.tensor_sha(torch, state["ref_r"])],
                comparison_temporary_peak_bytes=temporary, comparison_temporary_limit_bytes=TEMP_LIMIT,
                element_comparisons=4 * pool * ELEMENTS, backend_results=results)


def _reject(record, stage, checkpoint):
    record.update(status="numerical_rejection", gate_passed=False, rejection_stage=stage, timing_admitted=False)
    record.setdefault("validation", {}).update(active_pool_outputs_bit_exact=False, reference_outputs_bit_exact=False)
    record["calibration_admitted"] = False
    if record.get("periods"):
        record["ineligible_period_observations"] = record["periods"]
        record["periods"] = []
    checkpoint()


def _capture(torch, q, reset, norm, state, pool, backend, rows, stream, record, artifacts, checkpoint):
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    kernels = {}
    with torch.cuda.graph(graph, stream=stream):
        for pair in range(1152):
            slot = pair % pool
            x, residual = state["row_views"][rows][backend][slot]
            xb, rb = state["row_bit_views"][rows][backend][slot]
            kernel = reset.reset_pair(xb, rb, state["src_x_bits"][:rows], state["src_r_bits"][:rows])
            kernels[id(kernel)] = ("reset_m" + str(rows), kernel)
            returned = norm(x, residual, state["weight"])
            kernels[id(returned)] = ("candidate" if backend == "B" else "packing_four", returned)
    key = backend + "-m" + str(rows) + "-p" + str(pool)
    try:
        metadata = graph_metadata.graph_metadata(int(graph.raw_cuda_graph()))
    except graph_metadata.GraphInspectionError as exc:
        record.setdefault("graph_inspection_failures", []).append(dict(key=key, observation=exc.observation))
        checkpoint()
        raise
    record.setdefault("graphs", {})[key] = metadata
    for label, kernel in kernels.values():
        metadata_codegen = _save_codegen(q, kernel, label, artifacts, candidate=not label.startswith("reset_m"),
                                        expected_identity=state["expected_candidate_codegen"] if label == "candidate" else state["expected_four_codegen"] if label == "packing_four" else None)
        existing=record.setdefault('compiled_codegen',{}).get(label)
        if existing is not None and existing!=metadata_codegen:
            raise RuntimeError('Compiled identity changed between warmup and capture: '+label)
        record['compiled_codegen'][label]=metadata_codegen
    if not callable(getattr(graph, "instantiate", None)):
        raise RuntimeError("Torch graph cannot be instantiated explicitly before measurement")
    graph.instantiate()
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    checkpoint()
    return graph


def _measure(torch, graph, stream, bursts, *, rows=2048, telemetry_uuid=None):
    start_event = torch.cuda.Event(enable_timing=True, blocking=False, interprocess=False)
    end_event = torch.cuda.Event(enable_timing=True, blocking=True, interprocess=False)
    stream.synchronize()
    sampler = NvmlSampler(telemetry_uuid) if telemetry_uuid else None
    if sampler:
        sampler.start()
    burst_rows = []
    # One epoch/monotonic correlation outside the timed loop; derived epoch
    # boundaries retain the exact monotonic classification used by NVML.
    clock_correlation = dict(monotonic_seconds=time.perf_counter(), unix_time_seconds=time.time())
    end = None
    # CUDAGraph.replay launches on the CURRENT stream. Explicit event stream
    # arguments alone are insufficient: keep events and all8B replays together.
    with torch.cuda.stream(stream):
        cpu_start, process_start, begin = time.thread_time_ns(), time.process_time_ns(), time.perf_counter()
        try:
            for index in range(bursts):
                if time.perf_counter() - begin > PERIOD_LIMIT_SECONDS:
                    raise TimeoutError("Measured loop exceeded its finite180-second period bound")
                burst_begin = time.perf_counter()
                start_event.record(stream)
                for _ in range(8):
                    graph.replay()
                end_event.record(stream)
                end_event.synchronize()
                elapsed = float(start_event.elapsed_time(end_event)) / 1000.0
                if not math.isfinite(elapsed) or elapsed <= 0:
                    raise RuntimeError("Nonpositive/nonfinite R8 CUDA-event interval")
                burst_rows.append(dict(index=index, graph_replays=8, cuda_event_seconds=elapsed,
                                       start_monotonic_seconds=burst_begin, end_monotonic_seconds=time.perf_counter()))
            end = time.perf_counter()
            cpu_ns, process_ns = time.thread_time_ns() - cpu_start, time.process_time_ns() - process_start
        finally:
            telemetry_end = end if end is not None else time.perf_counter()
            telemetry = sampler.finish(begin, telemetry_end) if sampler else dict(status="unavailable", reason="No NVML collection in pilot calibration", coverage_complete=False)
    event_seconds = sum(row["cuda_event_seconds"] for row in burst_rows)
    return dict(**logical_work(bursts, rows=rows), rows=rows, wall_seconds=end - begin, cuda_event_seconds=event_seconds,
                calling_thread_cpu_ns=cpu_ns, process_cpu_ns=process_ns,
                cpu_scope="calling-thread loop including inter-burst bookkeeping; validation/capture/checkpoint excluded",
                period_start_monotonic_seconds=begin, period_end_monotonic_seconds=end, bursts=burst_rows,
                period_start_unix_time_seconds=clock_correlation["unix_time_seconds"] + begin - clock_correlation["monotonic_seconds"],
                period_end_unix_time_seconds=clock_correlation["unix_time_seconds"] + end - clock_correlation["monotonic_seconds"],
                clock_correlation=clock_correlation,
                end_event_constructor_request=dict(enable_timing=True, blocking=True, interprocess=False),
                event_flag_observation="Python constructor invocation; no CUDA event-flags getter used", telemetry=telemetry)


def run_prepared(plan, prepared, args, record, compiled_artifacts, checkpoint):
    # These checks MUST remain ahead of imports of Torch/Triton/reset kernels.
    identity = protocol.require_prepared(prepared, plan)
    gpu_lock.assert_supervised_worker()
    gpu_lock.assert_retained_for_runtime()
    timing = None
    if args.mode == "timing":
        timing = protocol.validate_timing_pin(plan, Path(args.timing_pin), eligibility_sha256=identity["eligibility_sha256"])
        if timing["sha256"] != identity["timing_pin_sha256"]:
            raise ValueError("Timing pin changed after prepared admission")
    elif args.mode != "pilot":
        raise ValueError("Unknown pipeline runtime mode")
    q = protocol.load_qualification_helpers(prepared, plan)
    import torch
    import triton
    reset = reset_views.load_prepared(require_capability=lambda: protocol.require_prepared(prepared,plan),
        assert_supervised_worker=gpu_lock.assert_supervised_worker,assert_retained_lock=gpu_lock.assert_retained_for_runtime)
    record["runtime_stage"] = "runtime_imports_after_prepared_and_shared_lock"
    record["environment"] = q.environment(torch, triton, q.k.load_plan(), prepared.manifest)
    record["runtime_library_maps"] = {"after_environment_query": q.native_library_maps()}
    q.verify_runtime_driver(record["runtime_library_maps"]["after_environment_query"], prepared.manifest)
    operator, schema = q.load_baseline(torch, Path(args.extension))
    from packing_loader import load_pair
    from four_prerequisite import four_evidence
    four_proof = four_evidence(protocol.ROOT)
    sources = {name:descriptor["sha256"] for category in ("candidate","fixture_origins") for name,descriptor in prepared.source_identity[category]["sources"].items()}
    sources.update(four_proof["source_files"])
    four_candidate,candidate,retained_four_modules = load_pair(protocol.ROOT,
        require_capability=lambda: protocol.require_prepared(prepared,plan),
        assert_supervised_worker=gpu_lock.assert_supervised_worker,
        assert_retained_lock=gpu_lock.assert_retained_for_runtime,
        expected_source_hashes=sources,sha=protocol.sha,two_helper=q)
    record["packing_loader"] = dict(original_four_globals_retained=True,original_two_loader_used=True,
        source_sha256=sources,scope="Module ownership evidence; actual binary identity checked after warmup/capture")
    record["loaded_schema"] = schema
    record["runtime_library_maps"]["after_extension_load"] = q.native_library_maps()
    q.verify_runtime_driver(record["runtime_library_maps"]["after_extension_load"], prepared.manifest)
    record["resources"] = {"before_allocation": _memory(torch)}
    checkpoint()
    if record["resources"]["before_allocation"]["free_bytes"] < plan["telemetry"]["pre_allocation_minimum_free_bytes"]:
        raise RuntimeError("Pre-allocation free memory cannot fit72GiB plus frozen reserve/source/reference")
    with torch.inference_mode():
        generator = torch.Generator(device="cuda").manual_seed(args.seed)
        src_x = torch.randn((2048, 4096), dtype=torch.bfloat16, device="cuda", generator=generator)
        src_r = torch.randn((2048, 4096), dtype=torch.bfloat16, device="cuda", generator=generator)
        weight = torch.randn((4096,), dtype=torch.bfloat16, device="cuda", generator=generator)
        pools = {}
        for name in ("A_x", "A_r", "B_x", "B_r"):
            pools[name] = torch.empty((1152, 2048, 4096), dtype=torch.bfloat16, device="cuda")
            record["resources"]["after_" + name + "_allocation"] = _memory(torch)
            checkpoint()
        state = dict(pools=pools, src_x=src_x, src_r=src_r, weight=weight,
                     expected_candidate_codegen=plan["registration"]["qualified_candidate_codegen"],
                     expected_four_codegen=plan["registration"]["packing_A"]["qualified_candidate_codegen"],
                     ref_x=torch.empty_like(src_x), ref_r=torch.empty_like(src_r),
                     src_x_bits=src_x.view(torch.int16), src_r_bits=src_r.view(torch.int16),
                     max_recorded_allocated_bytes=int(torch.cuda.max_memory_allocated()))
        state["views"] = {backend: [(pools[backend + "_x"][slot], pools[backend + "_r"][slot]) for slot in range(1152)] for backend in ("A", "B")}
        state["bit_views"] = {backend: [(x.view(torch.int16), residual.view(torch.int16)) for x, residual in state["views"][backend]] for backend in ("A", "B")}
        state['row_views']={rows:{backend:[(x[:rows],residual[:rows]) for x,residual in pairs] for backend,pairs in state['views'].items()} for rows in (1024,2048)}
        state['row_bit_views']={rows:{backend:[(x.view(torch.int16),residual.view(torch.int16)) for x,residual in pairs] for backend,pairs in state['row_views'][rows].items()} for rows in (1024,2048)}
        alias_checks=[]
        for rows,backends in state['row_views'].items():
            for backend,pairs in backends.items():
                for slot,pair in enumerate(pairs):
                    for index,tensor in enumerate(pair):
                        parent=state['views'][backend][slot][index]
                        if (tensor.data_ptr()!=parent.data_ptr() or tensor.untyped_storage().data_ptr()!=parent.untyped_storage().data_ptr()
                                or list(tensor.shape)!=[rows,4096] or list(tensor.stride())!=[4096,1]):
                            raise RuntimeError('Prefix/full view alias contract differs')
            alias_checks.append(dict(rows=rows,slots_per_backend=1152,views_checked=4608,prefix_base_and_storage_match=True))
        record['prefix_alias_qualification']=alias_checks
        state["pointer_identity"], state["source_hashes"] = _pointers(state), _hash_sources(q, torch, state)
        record["storage_identity"], record["immutable_source_hashes"] = state["pointer_identity"], state["source_hashes"]
        record["source_recipe"] = dict(seed=args.seed, method="torch.randn CUDA BF16 with one explicitly seeded generator; X then R then weight", shared_between_implementations=True)
        record["pool_bytes_both_implementations"] = sum(value.numel() * value.element_size() for value in pools.values())
        if record["pool_bytes_both_implementations"] != plan["tensor"]["total_pool_bytes_both_implementations"]:
            raise RuntimeError("Persistent pool allocation differs from72GiB contract")
        stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        record['compiled_codegen']={};record['reset_qualification']={}
        for rows in (1024,2048):
            with torch.cuda.stream(stream):
                reset_kernel=reset.reset_pair(*state['row_bit_views'][rows]['A'][0],state['src_x_bits'][:rows],state['src_r_bits'][:rows])
            stream.synchronize()
            label='reset_m'+str(rows)
            record['compiled_codegen'][label]=_save_codegen(q,reset_kernel,label,compiled_artifacts)
            if timing is not None and record['compiled_codegen'][label]!=timing['pin']['reset_codegen'][label]:
                raise RuntimeError('Pilot-frozen per-size reset codegen changed')
            if rows==2048 and record['compiled_codegen'][label]['artifact_sha256']['cubin']!='952f66b8c4627750e50d29c347ab49728e1e34f9398a101551891493f402375b':
                raise RuntimeError('Historical full reset cubin differs')
            checks=[_compare_tensor(torch,state['row_views'][rows]['A'][0][i],state[name][:rows])[0] for i,name in enumerate(('src_x','src_r'))]
            record['reset_qualification'][str(rows)]=dict(x_bit_mismatches=checks[0],residual_bit_mismatches=checks[1])
            checkpoint()
            if any(checks):
                _reject(record,'reset_bitcopy_m'+str(rows),checkpoint);return
            with torch.cuda.stream(stream):
                reset.reset_pair(*state['row_bit_views'][rows]['B'][0],state['src_x_bits'][:rows],state['src_r_bits'][:rows])
                warm_candidate=candidate(*state['row_views'][rows]['B'][0],weight)
                reset.reset_pair(*state['row_bit_views'][rows]['A'][0],state['src_x_bits'][:rows],state['src_r_bits'][:rows])
                warm_four=four_candidate(*state['row_views'][rows]['A'][0],weight)
            stream.synchronize()
            for label,kernel,identity_key in (('candidate',warm_candidate,'expected_candidate_codegen'),('packing_four',warm_four,'expected_four_codegen')):
                observed=_save_codegen(q,kernel,label,compiled_artifacts,candidate=True,expected_identity=state[identity_key])
                if label in record['compiled_codegen'] and observed!=record['compiled_codegen'][label]:
                    raise RuntimeError('Original normalization codegen changed across row sizes')
                record['compiled_codegen'][label]=observed
            checkpoint()
        pool_sizes = plan["tensor"]["pool_sizes"] if args.mode == "pilot" else [args.pool]
        graphs = {}
        for pool in pool_sizes:
            # Full2048-row graphs replay last so both complete active outputs,
            # including every1024-row tail, are valid before all measured periods.
            for rows in (1024,2048):
                for backend,norm in (('A',four_candidate),('B',candidate)):
                    graphs[backend,rows,pool]=_capture(torch,q,reset,norm,state,pool,backend,rows,stream,record,compiled_artifacts,checkpoint)
                left,right=(record['graphs'][backend+'-m'+str(rows)+'-p'+str(pool)] for backend in ('A','B'))
                if left['canonical_geometry_sha256']!=right['canonical_geometry_sha256']:
                    raise RuntimeError('Backend graph geometries differ at a paired row size')
        record["resources"]["after_all_capture"] = _memory(torch)
        checkpoint()
        if record["resources"]["after_all_capture"]["free_bytes"] < plan["telemetry"]["post_capture_minimum_free_bytes"]:
            raise RuntimeError("Post-capture free memory is below4GiB; no automatic pool shrink")
        record["validation"] = dict(reference_outputs_bit_exact=False, active_pool_outputs_bit_exact=False,
                                     source_hashes_stable=True, source_pointers_stable=True, graph_topology_valid=True)
        record["pilot_conditions"] = []
        record["periods"] = []
        if args.mode == "pilot":
            for pool in pool_sizes:
                for rows in (1024,2048):
                    for backend in ("A", "B"):
                        condition = dict(backend=backend, rows=rows, pool=pool, samples=[])
                        record["pilot_conditions"].append(condition)
                        for index in range(5):
                            before = _validate(torch, q, operator, state, pool, stream)
                            condition.setdefault("pre_validation", []).append(before)
                            checkpoint()
                            if not before["active_pool_outputs_bit_exact"]:
                                _reject(record, "pilot_pre_" + backend + "_p" + str(pool), checkpoint)
                                return
                            sample = _measure(torch, graphs[backend, rows, pool], stream, 1, rows=rows)
                            sample.update(index=index, replay_count=8)
                            condition["samples"].append(sample)
                            checkpoint()
                            after = _validate(torch, q, operator, state, pool, stream)
                            sample["validation"] = after
                            checkpoint()
                            if not after["active_pool_outputs_bit_exact"]:
                                _reject(record, "pilot_post_" + backend + "_p" + str(pool), checkpoint)
                                return
            record["calibration"] = derive_work(record["pilot_conditions"])
            record["telemetry"] = dict(status="unavailable", reason="Pilot uses calibration-only R8 samples; no held-out period telemetry", coverage_complete=False)
            record.update(status="qualified", gate_passed=True, timing_admitted=False)
        else:
            bursts = timing["replay_bursts_per_period"]
            order = rows_contract.period_order(plan["row_factorial"],args.seed)
            for index, (rows,backend) in enumerate(order):
                before = _validate(torch, q, operator, state, args.pool, stream)
                record["active_period"] = dict(index=index, backend=backend, rows=rows, pre_validation=before)
                checkpoint()
                if not before["active_pool_outputs_bit_exact"]:
                    _reject(record, "timing_pre_period_" + str(index), checkpoint)
                    return
                period = _measure(torch, graphs[backend, rows, args.pool], stream, bursts[str(rows)], rows=rows,
                                  telemetry_uuid=plan["registration"]["required_gpu_uuid"])
                period.update(index=index, backend=backend, pool=args.pool, pre_validation=before,
                              validation=dict(active_pool_outputs_bit_exact=False))
                record["periods"].append(period)
                checkpoint()
                after = _validate(torch, q, operator, state, args.pool, stream)
                period["validation"] = after
                checkpoint()
                if not after["active_pool_outputs_bit_exact"]:
                    _reject(record, "timing_post_period_" + str(index), checkpoint)
                    return
            period_telemetry = [period["telemetry"] for period in record["periods"]]
            samples = [sample for block in period_telemetry for sample in block.get("samples", [])]
            if samples:
                record["telemetry"] = dict(status="recorded", interval_seconds=1, samples=samples, sample_count=len(samples),
                                           coverage_complete=all(block.get("coverage_complete") is True for block in period_telemetry),
                                           periods=period_telemetry, scope="Measured periods only; capture/validation gaps are not sampled")
            else:
                record["telemetry"] = dict(status="unavailable", reason="; ".join(block.get("reason", "NVML unavailable") for block in period_telemetry),
                                           coverage_complete=False, periods=period_telemetry)
            record.update(status="measured", gate_passed=True, timing_admitted=True)
        # These aggregate claims are earned only by complete actual pre/post
        # validation coverage, never merely by successful graph capture.
        record["validation"].update(reference_outputs_bit_exact=True, active_pool_outputs_bit_exact=True)
        record["runtime_library_maps"]["after_complete"] = q.native_library_maps()
        record["resources"]["after_complete"] = _memory(torch)
        record["resources"]["max_recorded_allocator_peak_bytes"] = state["max_recorded_allocated_bytes"]
        record["runtime_stage"] = "complete_exact_reset_plus_normalization_pipeline"
        checkpoint()
