"""INTERNAL unexecuted numerical path. Use the CPU-gated CLI public entry point."""
import ctypes
from datetime import datetime, timezone
import importlib.util
import os
from pathlib import Path
import platform
import subprocess
import sys

import contract as k
import gpu_lock
from fixtures import make_inputs


def now():
    return datetime.now(timezone.utc).isoformat()


def native_library_maps():
    """Record actual mapped native paths; declarations alone do not identify a loader result."""
    paths = {}
    try:
        lines = Path("/proc/self/maps").read_text().splitlines()
    except OSError as exc:
        return dict(status="unavailable", reason=type(exc).__name__ + ": " + str(exc))
    for line in lines:
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith("/") and ".so" in fields[5]:
            paths.setdefault(fields[5], set()).add((fields[3], fields[4]))
    records = []
    for name in sorted(paths):
        path = Path(name)
        mapped = sorted(paths[name])
        item = dict(mapped_path=name, maps_file_identities=[dict(device=dev, inode=inode) for dev, inode in mapped])
        try:
            info = path.stat()
            item.update(resolved_path=str(path.resolve()), size_bytes=info.st_size,
                        device=info.st_dev, inode=info.st_ino)
            item["pathname_matches_maps_identity"] = all(
                int(inode) == info.st_ino
                and tuple(int(part, 16) for part in dev.split(":")) == (os.major(info.st_dev), os.minor(info.st_dev))
                for dev, inode in mapped)
            if path.name.startswith(("libcudart.so", "libcuda.so", "libstdc++.so")):
                item["pathname_file_sha256"] = k.sha(path.read_bytes())
        except OSError as exc:
            item["metadata_unavailable"] = type(exc).__name__ + ": " + str(exc)
        records.append(item)
    return dict(status="recorded", scope="Mapped paths and backing-file metadata, not mapped memory bytes", libraries=records)


def verify_runtime_driver(observation, manifest):
    """Require the reviewed host driver backing file, never a toolkit stub."""
    if observation.get("status") != "recorded":
        raise ValueError("Actual native maps are required for the custom-lane driver check")
    libraries = observation["libraries"]
    if any("/stubs/" in item.get(key, "") for item in libraries for key in ("mapped_path", "resolved_path")):
        raise ValueError("A CUDA stub path is actually mapped in the qualification worker")
    drivers = [item for item in libraries if Path(item["mapped_path"]).name.startswith("libcuda.so")]
    expected = manifest["runtime_driver_file"]
    if (len(drivers) != 1 or drivers[0].get("pathname_matches_maps_identity") is not True
            or drivers[0].get("resolved_path") != expected["resolved_path"]
            or drivers[0].get("pathname_file_sha256") != expected["sha256"]
            or drivers[0].get("size_bytes") != expected["size_bytes"]):
        raise ValueError("Actual mapped CUDA driver differs from the reviewed host driver file")


def tensor_sha(torch, tensor):
    cpu = tensor.detach().contiguous().cpu()
    return k.sha(ctypes.string_at(cpu.data_ptr(), cpu.numel() * cpu.element_size()))


def environment(torch, triton, plan, manifest):
    expected = plan["environment"]
    if (str(torch.__version__) != expected["torch"] or torch.version.cuda != expected["torch_cuda"]
            or platform.python_version() != manifest["software"]["python"]
            or triton.__version__ != manifest["software"]["triton"]):
        raise ValueError("Runtime Torch/CUDA/Python/Triton differs from the reviewed build manifest")
    if os.environ.get("VLLM_BATCH_INVARIANT", "0") not in ("", "0"):
        raise ValueError("Batch-invariant runtime mode is outside this qualification")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Exactly one available H100 is required")
    props = torch.cuda.get_device_properties(0)
    query = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader,nounits"],
                           check=True, capture_output=True, text=True, timeout=15)
    lines = query.stdout.strip().splitlines()
    if len(lines) != 1:
        raise ValueError("GPU inventory contains another device")
    name, uuid, driver = (value.strip() for value in lines[0].split(","))
    observed = dict(name=name, uuid=uuid, driver=driver, device_count=1,
                    compute_capability=[props.major, props.minor], total_memory_bytes=props.total_memory)
    if observed != manifest["gpu"] or name != expected["gpu_name"] or driver != expected["driver"]:
        raise ValueError("Runtime GPU/driver/UUID differs from the reviewed single-H100 manifest")
    return dict(**observed, torch=str(torch.__version__), torch_cuda=torch.version.cuda,
                python=platform.python_version(), triton=triton.__version__)


def load_baseline(torch, extension):
    name = "_C::fused_add_rms_norm"
    try:
        torch._C._dispatch_find_schema_or_throw(name, "")
    except RuntimeError:
        pass
    else:
        raise ValueError("The operator was registered before loading the reviewed extension")
    torch.ops.load_library(str(extension.resolve()))
    schema = torch._C._dispatch_find_schema_or_throw(name, "").schema()
    args = schema.arguments
    if (len(args) != 4 or [arg.name for arg in args] != ["input", "residual", "weight", "epsilon"]
            or str(args[0].type) != "Tensor" or str(args[1].type) != "Tensor"
            or str(args[2].type) not in ("Optional[Tensor]", "Tensor?") or str(args[3].type) != "float"
            or any(arg.alias_info is None or arg.alias_info.is_write is not True for arg in args[:2])
            or len(schema.returns) != 0 or not torch._C._dispatch_has_kernel_for_dispatch_key(name, "CUDA")):
        raise ValueError("Loaded operator schema or CUDA dispatcher registration differs from official source")
    return torch.ops._C.fused_add_rms_norm, str(schema)


def load_candidate(root):
    helpers = root / "experiments/rmsnorm-residual/vllm"
    candidate = root / "experiments/current-vllm-rounding-ablation"
    sources = (("grouped_kernel", helpers / "grouped_kernel.py"),
               ("shuffle_kernel", helpers / "shuffle_kernel.py"),
               ("late_round_kernel", candidate / "late_round_kernel.py"))
    for name, path in sources:
        if name in sys.modules:
            raise ValueError("Candidate module was already imported before its pinned load")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules["late_round_kernel"].fused_late_round


def buffer_contract(torch, tensors, rows, width):
    spans, pointers = [], []
    for index, tensor in enumerate(tensors):
        wanted = (width,) if index == 2 else (rows, width)
        if (tuple(tensor.shape) != wanted or tensor.dtype != torch.bfloat16 or not tensor.is_contiguous()
                or tensor.device.type != "cuda" or tensor.data_ptr() % 16):
            raise ValueError("Aligned contiguous BF16 input/residual/weight contract differs")
        lo, hi = tensor.data_ptr(), tensor.data_ptr() + tensor.numel() * tensor.element_size()
        if any(lo < end and begin < hi for begin, end in spans):
            raise ValueError("Qualification input/residual/weight buffers overlap")
        spans.append((lo, hi))
        pointers.append(lo)
    return pointers


def apply(torch, fn, inputs, rows, width, baseline=False):
    tensors = tuple(value.clone() for value in inputs)
    pointers = buffer_contract(torch, tensors, rows, width)
    before = tensor_sha(torch, tensors[2])
    returned = fn(*tensors)
    torch.cuda.synchronize()
    if baseline and returned is not None:
        raise ValueError("Official in-place operator unexpectedly returned a value")
    if buffer_contract(torch, tensors, rows, width) != pointers or tensor_sha(torch, tensors[2]) != before:
        raise ValueError("Input/residual pointers changed or immutable weight was modified")
    return tensors, returned, dict(input=pointers[0], residual=pointers[1], weight=pointers[2])


def compare(torch, reference, changed):
    mismatches, first = {}, {}
    for label, left, right in (("normalized_output", reference[0], changed[0]),
                               ("updated_residual", reference[1], changed[1])):
        different = left.view(torch.int16) != right.view(torch.int16)
        count = int(different.sum().item())
        mismatches[label] = count
        if count:
            i, j = different.nonzero()[0].tolist()
            first[label] = dict(row=i, column=j, baseline_bits=int(left.view(torch.int16)[i, j].item()) & 65535,
                                candidate_bits=int(right.view(torch.int16)[i, j].item()) & 65535)
    return dict(bit_mismatches=mismatches, first_differences=first, passed=not any(mismatches.values()))


def codegen(kernel):
    artifacts, unavailable = {}, {}
    for name in ("ptx", "cubin", "sass", "ttgir"):
        try:
            value = kernel.asm.get(name)
        except Exception as exc:
            if name in ("ptx", "cubin"):
                raise
            unavailable[name] = type(exc).__name__ + ": " + str(exc)[:300]
            continue
        if value is not None:
            artifacts[name] = value.encode() if isinstance(value, str) else bytes(value)
    if "ptx" not in artifacts or "cubin" not in artifacts:
        raise ValueError("Candidate must retain actual compiled PTX and cubin before recheck")
    metadata = dict(num_warps=int(kernel.metadata.num_warps),
                    artifact_sha256={name: k.sha(value) for name, value in artifacts.items()}, unavailable=unavailable)
    if metadata["num_warps"] != 8:
        raise ValueError("Unchanged candidate must compile with eight warps")
    for attr in ("n_regs", "n_spills"):
        value = getattr(kernel, attr, None)
        if value is not None:
            metadata[attr] = int(value)
    return metadata, artifacts


def stable_codegen_identity(metadata):
    return dict(num_warps=metadata["num_warps"],
                artifact_sha256={name: metadata["artifact_sha256"][name] for name in ("ptx", "cubin")},
                **{name: metadata[name] for name in ("n_regs", "n_spills") if name in metadata})


def _run_prepared(plan, build, proof, rows, seed, record, compiled_artifacts, *, checkpoint, root=k.ROOT):
    # A dictionary with a nonempty revision is not a verified proof. Only the
    # capability created by the successful CPU frozen_gate may reach imports.
    k.require_registered(plan)
    k.require_validation_seal(proof, plan, build)
    gpu_lock.assert_supervised_worker()
    gpu_lock.assert_retained_for_runtime()
    k.local_sources(plan, root)
    if k.sha(Path(build["extension"]["path"]).read_bytes()) != build["extension"]["sha256"]:
        raise ValueError("Pinned extension bytes changed before runtime imports")
    import torch
    import triton

    record["environment"] = environment(torch, triton, plan, build["manifest"])
    record["runtime_library_maps"] = {"after_environment_query": native_library_maps()}
    verify_runtime_driver(record["runtime_library_maps"]["after_environment_query"], build["manifest"])
    record["runtime_stage"] = "environment_verified"
    checkpoint()
    torch.cuda.set_device(0)
    operator, schema = load_baseline(torch, Path(build["extension"]["path"]))
    candidate = load_candidate(root)
    record["runtime_library_maps"]["after_extension_load"] = native_library_maps()
    verify_runtime_driver(record["runtime_library_maps"]["after_extension_load"], build["manifest"])
    record["loaded_schema"] = schema
    record["runtime_stage"] = "reviewed_extension_loaded_and_cuda_schema_verified"
    checkpoint()
    record["dispatch_scope"] = "Manifest-reviewed current-source dispatch; CUDA registration checked at runtime"
    baseline = lambda x, residual, weight: operator(x, residual, weight, plan["epsilon"])
    generator = torch.Generator(device="cuda:0").manual_seed(seed)
    with torch.inference_mode():
        for name in plan["fixtures"]:
            inputs = make_inputs(torch, name, rows, generator, "cuda:0", plan["width"])
            original = [tensor_sha(torch, tensor) for tensor in inputs]
            case = dict(fixture=name, input_sha256=original, passes=[])
            record["fixtures"].append(case)
            for pass_index in range(plan["passes_per_fixture"]):
                reference, _, reference_ptrs = apply(torch, baseline, inputs, rows, plan["width"], baseline=True)
                record["baseline_call_count"] += 1
                changed, kernel, changed_ptrs = apply(torch, candidate, inputs, rows, plan["width"])
                record["candidate_call_count"] += 1
                metadata, artifacts = codegen(kernel)
                binary = metadata["artifact_sha256"]["cubin"]
                if (record.get("candidate_codegen") is not None
                        and stable_codegen_identity(metadata) != stable_codegen_identity(record["candidate_codegen"])):
                    raise ValueError("Candidate code generation changed within a qualification unit")
                if record.get("candidate_codegen") is None:
                    record["candidate_codegen"] = metadata
                record.setdefault("codegen_observations", []).append(dict(fixture=name, pass_index=pass_index, **metadata))
                compiled_artifacts.update({binary + "-" + k.sha(value) + "." + key: value for key, value in artifacts.items()})
                comparison = compare(torch, reference, changed)
                comparison.update(pass_index=pass_index, phase="first_pass_codegen_capture" if pass_index == 0 else "post_binary_recheck",
                                  baseline_pointers=reference_ptrs, candidate_pointers=changed_ptrs,
                                  candidate_cubin_sha256=binary,
                                  output_sha256=dict(baseline=[tensor_sha(torch, value) for value in reference[:2]],
                                                     candidate=[tensor_sha(torch, value) for value in changed[:2]]))
                case["passes"].append(comparison)
                if [tensor_sha(torch, tensor) for tensor in inputs] != original:
                    raise ValueError("An immutable source input or weight changed")
                record["runtime_stage"] = "fixture_pass_completed"
                checkpoint()
            case["passed"] = all(item["passed"] for item in case["passes"])
            checkpoint()
    expected = len(plan["fixtures"]) * plan["passes_per_fixture"]
    if record["candidate_call_count"] != expected or record["baseline_call_count"] != expected or expected <= 0:
        raise ValueError("Qualification did not execute every registered baseline/candidate call")
    record["gate_passed"] = all(case["passed"] for case in record["fixtures"])
    record["runtime_library_maps"]["after_all_fixture_passes"] = native_library_maps()
    record["runtime_stage"] = "all_fixture_passes_completed"
