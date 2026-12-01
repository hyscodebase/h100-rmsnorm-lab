"""INTERNAL reset-plus-normalization runtime; import-safe on a CPU-only host.

No Torch/Triton/CUDA imports occur until the sealed protocol capability and
supervised shared lock have been checked. This source has not executed a GPU.
"""
import math
import os
from pathlib import Path
import statistics
import time

import protocol
import gpu_lock
import graph_metadata

ELEMENTS = 2048 * 4096
TEMP_LIMIT = 64 * (1 << 20)
PERIOD_LIMIT_SECONDS = 180


def _candidate_identity(plan):
    reg = plan["registration"]
    return dict(num_warps=reg["candidate_num_warps"],n_regs=reg["candidate_registers"],n_spills=reg["candidate_spills"],
                artifact_sha256=dict(ptx=reg["candidate_ptx_sha256"],cubin=reg["candidate_cubin_sha256"]))


def _validate_codegen_identity(identity):
    if (not isinstance(identity,dict) or type(identity.get("num_warps")) is not int or identity["num_warps"] != 4
            or any(type(identity.get(n)) is not int or identity[n] < 0 for n in ("n_regs","n_spills"))
            or set(identity.get("artifact_sha256",{})) != {"ptx","cubin"}
            or any(not isinstance(value,str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value)
                   for value in identity["artifact_sha256"].values())):
        raise ValueError("Actual qualified four-warp PTX/cubin/resources are required")
    return identity


def derive_work(conditions):
    """Pure-CPU calibration from five actual R8-burst samples per condition."""
    expected = {(backend, 1) for backend in ("A", "B")}
    if len(conditions) != 2 or {(c["backend"], c["pool"]) for c in conditions} != expected:
        raise ValueError("Pilot requires the two unique backend/P1 conditions")
    projections = []
    for condition in conditions:
        samples = condition["samples"]
        if len(samples) != 5:
            raise ValueError("Pilot requires five samples per condition")
        for sample in samples:
            if sample.get("replay_count") != 8 or any(
                    isinstance(sample.get(key), bool) or not isinstance(sample.get(key), (int, float))
                    or not math.isfinite(sample[key]) or sample[key] <= 0
                    for key in ("wall_seconds", "cuda_event_seconds")):
                raise ValueError("Pilot sample must be a finite positive R8 burst")
        projections.append(dict(backend=condition["backend"], pool=condition["pool"],
                                median_cuda_event_seconds=statistics.median(s["cuda_event_seconds"] for s in samples),
                                median_wall_seconds=statistics.median(s["wall_seconds"] for s in samples)))
    bursts = math.ceil(30.0 / min(p["median_cuda_event_seconds"] for p in projections))
    for item in projections:
        item["projected_cuda_event_seconds"] = bursts * item["median_cuda_event_seconds"]
        item["projected_wall_seconds"] = bursts * item["median_wall_seconds"]
    result = dict(replay_bursts_per_period=bursts,
                  fastest_projected_cuda_event_seconds=min(p["projected_cuda_event_seconds"] for p in projections),
                  slowest_projected_wall_seconds=max(p["projected_wall_seconds"] for p in projections),
                  condition_projections=projections)
    if result["slowest_projected_wall_seconds"] > 90:
        raise ValueError("One common event-targeted work count cannot satisfy the 90-second wall projection cap")
    return result


def logical_work(bursts, replays=8, pairs=1152, rows=2048, width=4096):
    if any(type(v) is not int or v <= 0 for v in (bursts, replays, pairs, rows, width)):
        raise ValueError("Work counts must be positive integers")
    calls = bursts * replays * pairs
    return dict(replay_bursts=bursts, graph_replays=bursts * replays, reset_calls=calls,
                norm_calls=calls, normalized_rows=calls * rows,
                modeled_xr_bytes=calls * rows * width * 16,
                traffic_scope="16 modeled X/R bytes per element; weights/cache/extra C rereads excluded; not measured HBM traffic")



def _codegen(kernel):
    """Preserve bounded actual artifacts without applying q4's candidate gate to reset8."""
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
        _validate_codegen_identity(expected_identity)
        actual = dict(num_warps=metadata["num_warps"],n_regs=metadata.get("n_regs"),n_spills=metadata.get("n_spills"),
                      artifact_sha256={n:metadata["artifact_sha256"][n] for n in ("ptx","cubin")})
        if actual != expected_identity:
            raise RuntimeError("Candidate compiled identity/resources differ from the future positive four-warp qualification: "+str(actual))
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


def _capture(torch, q, reset, norm, state, pool, backend, stream, record, artifacts, checkpoint):
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    kernels = {}
    with torch.cuda.graph(graph, stream=stream):
        for pair in range(1152):
            slot = pair % pool
            x, residual = state["views"][backend][slot]
            xb, rb = state["bit_views"][backend][slot]
            kernel = reset.reset_pair(xb, rb, state["src_x_bits"], state["src_r_bits"])
            kernels[id(kernel)] = ("reset", kernel)
            returned = norm(x, residual, state["weight"])
            if backend == "B":
                kernels[id(returned)] = ("candidate", returned)
    key = backend + "-p" + str(pool)
    try:
        metadata = graph_metadata.graph_metadata(int(graph.raw_cuda_graph()))
    except graph_metadata.GraphInspectionError as exc:
        record.setdefault("graph_inspection_failures", []).append(dict(key=key, observation=exc.observation))
        checkpoint()
        raise
    record.setdefault("graphs", {})[key] = metadata
    for label, kernel in kernels.values():
        metadata_codegen = _save_codegen(q, kernel, label, artifacts, candidate=label == "candidate",
                                        expected_identity=state["expected_candidate_codegen"] if label == "candidate" else None)
        record.setdefault("compiled_codegen", {})[label] = metadata_codegen
    if not callable(getattr(graph, "instantiate", None)):
        raise RuntimeError("Torch graph cannot be instantiated explicitly before measurement")
    graph.instantiate()
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    checkpoint()
    return graph


def _counter_read(counter):
    try:
        return counter.read_endpoint()
    except Exception as exc:
        return dict(api_status="exception",field_status=None,energy_mj=None,
                    error=dict(type=type(exc).__name__,message=str(exc)))


def _resource_snapshot(counter):
    try:
        return counter.resource_snapshot()
    except Exception as exc:
        return dict(status="unavailable",error=dict(type=type(exc).__name__,message=str(exc)),
                    scope="Point observation outside the energy/work boundary; no continuous coverage or average")


def _energy_failure(record,reason,checkpoint):
    record.update(status="energy_inconclusive",gate_passed=False,energy_admitted=False,timing_admitted=False,
                  inconclusive_reason=str(reason),rejection_stage="field83_energy_or_process_admission")
    checkpoint()


def _counter_advancement(opening,closing):
    """Support qualification only, never a primary measured energy interval."""
    keys = ("energy_mj","timestamp_us")
    valid = (all(type(endpoint.get(key)) is int and endpoint[key] >= 0
                 for endpoint in (opening,closing) for key in keys)
             and all(closing[key] > opening[key] for key in keys))
    return dict(status="valid" if valid else "inconclusive",opening=opening,closing=closing,
                scope="Counter advancement across explicitly recorded finite support work; not primary period energy or isolated operator energy")


def _measure(torch, graph, stream, bursts, *, counter=None, energy_api=None, on_error=None):
    """Only two endpoint queries; resource/process snapshots remain outside them.

    No filesystem checkpoint or internal sampler runs between valid endpoint
    queries. Invalid counter evidence is retained without an automatic replay.
    """
    start_event = torch.cuda.Event(enable_timing=True, blocking=False, interprocess=False)
    end_event = torch.cuda.Event(enable_timing=True, blocking=True, interprocess=False)
    stream.synchronize()
    resource_before = _resource_snapshot(counter) if counter else None
    clock_correlation = dict(monotonic_ns=time.perf_counter_ns(),unix_time_seconds=time.time())
    opening = closing = None
    burst_rows = []
    result = dict(resource_before=resource_before,
                  observer_pid=os.getpid(),work_clock="time.perf_counter_ns",
                  resource_scope="Point resource/process observations outside the field83 endpoint boundary; not period averages or continuous coverage")
    with torch.cuda.stream(stream):
        if counter:
            before_admission = energy_api.resource_process_admissible(resource_before,own_pid=os.getpid())
            result["resource_admission_before"] = before_admission
            if before_admission.get("eligible") is not True:
                result.update(work_performed=False,energy=dict(status="not_collected",reason="Process inventory inadmissible before opening energy"),
                              energy_admission=dict(status="inconclusive",reason="resource_process_before"))
                return result
            opening = _counter_read(counter)
            opening_status = energy_api.reading_status(opening)
            result.update(energy_opening=opening,opening_status=opening_status)
            if opening_status.get("status") != "valid":
                result.update(work_performed=False,energy=dict(status="inconclusive",reasons=["Opening counter endpoint is invalid"],opening_status=opening_status),
                              energy_admission=dict(status="inconclusive",reason="opening_endpoint_invalid"),
                              resource_after=_resource_snapshot(counter))
                return result
        cpu_start,process_start = time.thread_time_ns(),time.process_time_ns()
        begin_ns = time.perf_counter_ns()
        end_ns = None
        try:
            for index in range(bursts):
                if (time.perf_counter_ns()-begin_ns)/1e9 > PERIOD_LIMIT_SECONDS:
                    raise TimeoutError("Measured loop exceeded its finite180-second period bound")
                burst_begin = time.perf_counter_ns()
                start_event.record(stream)
                for _ in range(8): graph.replay()
                end_event.record(stream)
                end_event.synchronize()
                elapsed = float(start_event.elapsed_time(end_event))/1000
                if not math.isfinite(elapsed) or elapsed <= 0:
                    raise RuntimeError("Nonpositive/nonfinite R8 CUDA-event interval")
                burst_rows.append(dict(index=index,graph_replays=8,cuda_event_seconds=elapsed,
                    start_monotonic_seconds=burst_begin/1e9,end_monotonic_seconds=time.perf_counter_ns()/1e9))
            end_ns = time.perf_counter_ns()
            cpu_ns,process_ns = time.thread_time_ns()-cpu_start,time.process_time_ns()-process_start
        except Exception as exc:
            failed_at_ns = time.perf_counter_ns()
            if counter: closing = _counter_read(counter)
            result.update(work_performed=True,completed_bursts=burst_rows,work_start_ns=begin_ns,work_end_unconfirmed_ns=failed_at_ns,
                          energy_closing=closing,resource_after=_resource_snapshot(counter) if counter else None,
                          error=dict(type=type(exc).__name__,message=str(exc)))
            if on_error: on_error(result)
            raise
        if counter: closing = _counter_read(counter)
    if counter:
        assessment = energy_api.validate_pair(opening,closing,begin_ns,end_ns,
                    max_padding_ns=50_000_000,expected_rows=logical_work(bursts)["normalized_rows"])
    else:
        assessment = dict(status="not_collected",reason="Pilot calibrates fixed R8 work; primary energy belongs to held-out periods")
    resource_after = _resource_snapshot(counter) if counter else None
    after_admission = energy_api.resource_process_admissible(resource_after,own_pid=os.getpid()) if counter else None
    admitted = assessment.get("status") == "valid" and result.get("resource_admission_before",{}).get("eligible") is True and after_admission.get("eligible") is True if counter else False
    admission = dict(status="valid" if admitted else "inconclusive",counter_pair_status=assessment.get("status"),
                     reason=None if admitted else "counter_pair_or_process_context_invalid") if counter else dict(status="not_collected")
    begin,end = begin_ns/1e9,end_ns/1e9
    result.update(logical_work(bursts))
    result.update(work_performed=True,wall_seconds=(end_ns-begin_ns)/1e9,
        cuda_event_seconds=sum(row["cuda_event_seconds"] for row in burst_rows),
        calling_thread_cpu_ns=cpu_ns,process_cpu_ns=process_ns,
        cpu_scope="calling-thread replay loop including inter-burst bookkeeping; counter/resource queries, validation and checkpoint excluded",
        period_start_monotonic_seconds=begin,period_end_monotonic_seconds=end,work_start_ns=begin_ns,work_end_ns=end_ns,
        period_start_unix_time_seconds=clock_correlation["unix_time_seconds"]+(begin_ns-clock_correlation["monotonic_ns"])/1e9,
        period_end_unix_time_seconds=clock_correlation["unix_time_seconds"]+(end_ns-clock_correlation["monotonic_ns"])/1e9,
        bursts=burst_rows,clock_correlation=clock_correlation,energy_opening=opening,energy_closing=closing,energy=assessment,
        energy_admission=admission,resource_admission_after=after_admission,
        energy_scope="Gross device-wide field83 counter difference; boundary process snapshots do not prove whole-period exclusivity; attribution assumes that recorded context, not isolated operator energy",
        resource_after=resource_after,end_event_constructor_request=dict(enable_timing=True,blocking=True,interprocess=False),
        event_flag_observation="Python constructor invocation; no CUDA event-flags getter used")
    return result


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
    import energy_counter
    try:
        counter = energy_counter.NvmlEnergy(plan["registration"]["required_gpu_uuid"])
    except Exception as exc:
        record["counter_initialization_error"] = dict(type=type(exc).__name__,message=str(exc))
        _energy_failure(record,"Counter initialization failed; no primary period started",checkpoint)
        return
    try:
        _run_with_counter(plan,prepared,args,record,compiled_artifacts,checkpoint,identity,timing,counter,energy_counter)
    finally:
        try:
            counter.close()
        except Exception as exc:
            record["counter_shutdown_error"] = dict(type=type(exc).__name__,message=str(exc))
            checkpoint()


def _run_with_counter(plan,prepared,args,record,compiled_artifacts,checkpoint,identity,timing,counter,energy_api):
    probe = _counter_read(counter)
    record["energy_counter_capability_probe"] = probe
    probe_status = energy_api.reading_status(probe)
    record["energy_counter_capability_probe_status"] = probe_status
    checkpoint()
    if probe_status.get("status") != "valid":
        _energy_failure(record,"Field83 counter support probe is invalid; no primary period started",checkpoint)
        return
    q = protocol.load_qualification_helpers(prepared, plan)
    import torch
    import triton
    import reset_kernel as reset
    record["runtime_stage"] = "runtime_imports_after_prepared_and_shared_lock"
    record["environment"] = q.environment(torch, triton, q.k.load_plan(), prepared.manifest)
    record["runtime_library_maps"] = {"after_environment_query": q.native_library_maps()}
    q.verify_runtime_driver(record["runtime_library_maps"]["after_environment_query"], prepared.manifest)
    operator, schema = q.load_baseline(torch, Path(args.extension))
    candidate = q.load_candidate(protocol.ROOT)
    record["loaded_schema"] = schema
    record["runtime_library_maps"]["after_extension_load"] = q.native_library_maps()
    q.verify_runtime_driver(record["runtime_library_maps"]["after_extension_load"], prepared.manifest)
    record["resources"] = {"before_allocation": _memory(torch)}
    checkpoint()
    if record["resources"]["before_allocation"]["free_bytes"] < plan["qualification"]["pre_allocation_minimum_free_bytes"]:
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
                     expected_candidate_codegen=_candidate_identity(plan),
                     ref_x=torch.empty_like(src_x), ref_r=torch.empty_like(src_r),
                     src_x_bits=src_x.view(torch.int16), src_r_bits=src_r.view(torch.int16),
                     max_recorded_allocated_bytes=int(torch.cuda.max_memory_allocated()))
        state["views"] = {backend: [(pools[backend + "_x"][slot], pools[backend + "_r"][slot]) for slot in range(1152)] for backend in ("A", "B")}
        state["bit_views"] = {backend: [(x.view(torch.int16), residual.view(torch.int16)) for x, residual in state["views"][backend]] for backend in ("A", "B")}
        state["pointer_identity"], state["source_hashes"] = _pointers(state), _hash_sources(q, torch, state)
        record["storage_identity"], record["immutable_source_hashes"] = state["pointer_identity"], state["source_hashes"]
        record["source_recipe"] = dict(seed=args.seed, method="torch.randn CUDA BF16 with one explicitly seeded generator; X then R then weight", shared_between_implementations=True)
        record["pool_bytes_both_implementations"] = sum(value.numel() * value.element_size() for value in pools.values())
        if record["pool_bytes_both_implementations"] != plan["tensor"]["logical_output_pool_bytes_both_backends"]:
            raise RuntimeError("Persistent pool allocation differs from72GiB contract")
        stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            reset_kernel = reset.reset_pair(*state["bit_views"]["A"][0], state["src_x_bits"], state["src_r_bits"])
        stream.synchronize()
        record["compiled_codegen"] = {"reset": _save_codegen(q, reset_kernel, "reset", compiled_artifacts)}
        reset_checks = [_compare_tensor(torch, state["views"]["A"][0][index], state[name])[0] for index, name in enumerate(("src_x", "src_r"))]
        record["reset_qualification"] = dict(x_bit_mismatches=reset_checks[0], residual_bit_mismatches=reset_checks[1])
        checkpoint()
        if any(reset_checks):
            _reject(record, "reset_bitcopy_before_normalization", checkpoint)
            return
        with torch.cuda.stream(stream):
            reset.reset_pair(*state["bit_views"]["B"][0], state["src_x_bits"], state["src_r_bits"])
            warm_candidate = candidate(*state["views"]["B"][0], weight)
            operator(*state["views"]["A"][0], weight, 1e-6)
        stream.synchronize()
        record["compiled_codegen"]["candidate"] = _save_codegen(q, warm_candidate, "candidate", compiled_artifacts, candidate=True,
            expected_identity=_candidate_identity(plan))
        checkpoint()
        pool_sizes = [1]
        record["active_pool_size"] = 1
        graphs = {}
        for pool in pool_sizes:
            for backend, norm in (("A", lambda x, r, w: operator(x, r, w, 1e-6)), ("B", candidate)):
                graphs[backend, pool] = _capture(torch, q, reset, norm, state, pool, backend, stream, record, compiled_artifacts, checkpoint)
            left, right = (record["graphs"][backend + "-p" + str(pool)] for backend in ("A", "B"))
            if left["canonical_geometry_sha256"] != right["canonical_geometry_sha256"]:
                raise RuntimeError("Backend graph geometries differ")
        record["resources"]["after_all_capture"] = _memory(torch)
        checkpoint()
        if record["resources"]["after_all_capture"]["free_bytes"] < plan["qualification"]["post_capture_minimum_free_bytes"]:
            raise RuntimeError("Post-capture free memory is below4GiB; no automatic pool shrink")
        record["validation"] = dict(reference_outputs_bit_exact=False, active_pool_outputs_bit_exact=False,
                                     source_hashes_stable=False, source_pointers_stable=False, graph_topology_valid=True)
        record["pilot_conditions"] = []
        record["periods"] = []
        if args.mode == "pilot":
            support_before = _validate(torch,q,operator,state,1,stream)
            record["counter_support_pre_validation"] = support_before
            checkpoint()
            if not support_before["active_pool_outputs_bit_exact"]:
                _reject(record,"counter_support_pre_work",checkpoint)
                return
            support_resource_before = _resource_snapshot(counter)
            support_opening = _counter_read(counter)
            record["energy_counter_probe"] = support_opening
            opening_status = energy_api.reading_status(support_opening)
            if opening_status.get("status") != "valid":
                record["counter_support_qualification"] = dict(status="inconclusive",opening=support_opening,
                    opening_status=opening_status,resource_before=support_resource_before)
                _energy_failure(record,"Support-work opening field83 endpoint is invalid",checkpoint)
                return
            support_work = _measure(torch,graphs["A",1],stream,plan["pilot"]["counter_probe_bursts"])
            support_closing = _counter_read(counter)
            support_resource_after = _resource_snapshot(counter)
            closing_status = energy_api.reading_status(support_closing)
            support = _counter_advancement(support_opening,support_closing)
            support["scope"] = "Field83 advancement during dedicated finite current-C support work; not a primary energy or isolated operator result"
            record["counter_support_qualification"] = dict(**support,**logical_work(plan["pilot"]["counter_probe_bursts"]),
                work=support_work,closing_status=closing_status,pre_validation=support_before,
                resource_before=support_resource_before,resource_after=support_resource_after)
            checkpoint()
            support_after = _validate(torch,q,operator,state,1,stream)
            record["counter_support_qualification"]["post_validation"] = support_after
            checkpoint()
            if not support_after["active_pool_outputs_bit_exact"]:
                _reject(record,"counter_support_post_work",checkpoint)
                return
            if closing_status.get("status") != "valid" or support["status"] != "valid":
                _energy_failure(record,"Counter did not validly advance during dedicated finite support work",checkpoint)
                return
            for pool in pool_sizes:
                for backend in ("A", "B"):
                    condition = dict(backend=backend, pool=pool, samples=[])
                    record["pilot_conditions"].append(condition)
                    for index in range(5):
                        before = _validate(torch, q, operator, state, pool, stream)
                        condition.setdefault("pre_validation", []).append(before)
                        checkpoint()
                        if not before["active_pool_outputs_bit_exact"]:
                            _reject(record, "pilot_pre_" + backend + "_p" + str(pool), checkpoint)
                            return
                        sample = _measure(torch, graphs[backend, pool], stream, 1)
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
            record["telemetry"] = dict(status="not_collected", reason="No periodic sampler; primary field83 endpoint evidence belongs to held-out periods")
            record.update(status="qualified", gate_passed=True, timing_admitted=False)
        else:
            bursts = timing["replay_bursts_per_period"]
            order = plan["timing"]["order_balance"][str(args.seed)]["backend_order"]
            for index, backend in enumerate(order):
                before = _validate(torch, q, operator, state, args.pool, stream)
                record["active_period"] = dict(index=index, backend=backend, pre_validation=before)
                checkpoint()
                if not before["active_pool_outputs_bit_exact"]:
                    _reject(record, "timing_pre_period_" + str(index), checkpoint)
                    return
                def preserve_measurement_error(observation):
                    record["active_period"]["measurement_error_observation"] = observation
                    checkpoint()
                period = _measure(torch, graphs[backend, 1], stream, bursts,counter=counter,energy_api=energy_api,
                                  on_error=preserve_measurement_error)
                period.update(index=index, backend=backend, pool=args.pool, pre_validation=before,
                              validation=dict(active_pool_outputs_bit_exact=False))
                record["periods"].append(period)
                checkpoint()
                if not period.get("work_performed"):
                    _energy_failure(record,"Primary work was not enqueued: "+str(period.get("energy_admission",{}).get("reason")),checkpoint)
                    return
                after = _validate(torch, q, operator, state, 1, stream)
                period["validation"] = after
                checkpoint()
                if not after["active_pool_outputs_bit_exact"]:
                    _reject(record, "timing_post_period_" + str(index), checkpoint)
                    return
                if period["energy_admission"].get("status") != "valid":
                    _energy_failure(record,"Energy endpoint/timestamp admission failed for period "+str(index)+": "+str(period["energy"]),checkpoint)
                    return
            record["telemetry"] = dict(status="endpoint_and_boundary_snapshots",continuous_coverage=False,
                scope="Field83 endpoint pairs plus before/after point resource/process snapshots; no interpolation or power integration")
            record.update(status="measured",gate_passed=True,timing_admitted=True,energy_admitted=True)
        # These aggregate claims are earned only by complete actual pre/post
        # validation coverage, never merely by successful graph capture.
        record["validation"].update(reference_outputs_bit_exact=True, active_pool_outputs_bit_exact=True,
                                    source_hashes_stable=True,source_pointers_stable=True)
        record["runtime_library_maps"]["after_complete"] = q.native_library_maps()
        record["resources"]["after_complete"] = _memory(torch)
        record["resources"]["max_recorded_allocator_peak_bytes"] = state["max_recorded_allocated_bytes"]
        record["runtime_stage"] = "complete_exact_P1_field83_energy_pipeline"
        checkpoint()
