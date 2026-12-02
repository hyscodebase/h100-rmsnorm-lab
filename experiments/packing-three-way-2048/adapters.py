"""Import-inert backend and capture contracts for a future reviewed runtime.

No Torch, Triton, native helper, filesystem, network, or GPU imports occur in
this module. A caller must inject already-qualified operations after a future
registration gate. These helpers alone are not a source/build capability.
"""
from dataclasses import dataclass
import hashlib
from collections.abc import Mapping
from types import MappingProxyType

import protocol

EXPECTED_CODEGEN = MappingProxyType({
    "four_physical": MappingProxyType({
        "num_warps": 4, "n_regs": 56, "n_spills": 0,
        "cubin_sha256": "495862213228f5dc88854ae3b31d76e86f38dd6f77e0843e368d053b2cf12873",
    }),
    "two_physical": MappingProxyType({
        "num_warps": 2, "n_regs": 96, "n_spills": 0,
        "cubin_sha256": "e2e2085c38de51ed9806b947d8701233e312efc03ac7f8d35c3bd315090b1901",
    }),
})


@dataclass(frozen=True)
class BackendAdapter:
    name: str
    kind: str
    invoke: object
    expected_codegen: dict | None


def _callable(value, label):
    if not callable(value):
        raise TypeError(label + " must be an injected callable")
    return value


def bind_cpp(operator):
    """Wrap the qualified in-place op; it must return None after mutation."""
    operator = _callable(operator, "Qualified C++ operator")

    def invoke(x, residual, weight):
        result = operator(x, residual, weight, 1e-6)
        if result is not None:
            raise RuntimeError("Qualified C++ operator must return None")
        return None

    return BackendAdapter("qualified_cpp", "cpp", invoke, None)


def bind_triton(name, launch):
    """Wrap an original Triton launcher with its immutable qualified identity."""
    if name not in EXPECTED_CODEGEN:
        raise ValueError("Unknown original Triton backend")
    launch = _callable(launch, name + " launcher")
    validate_expected_codegen(EXPECTED_CODEGEN[name], name)

    def invoke(x, residual, weight):
        compiled = launch(x, residual, weight)
        if compiled is None:
            raise RuntimeError(name + " launch did not return compiled JIT metadata")
        validate_compiled_codegen(compiled, name)
        return compiled

    return BackendAdapter(name, "triton", invoke, dict(EXPECTED_CODEGEN[name]))


def bind_four(launch):
    return bind_triton("four_physical", launch)


def bind_two(launch):
    return bind_triton("two_physical", launch)


def bind_all(cpp_operator, four_launcher, two_launcher):
    """Bind all roles from explicit loader results; performs no imports itself."""
    adapters = {
        "qualified_cpp": bind_cpp(cpp_operator),
        "four_physical": bind_four(four_launcher),
        "two_physical": bind_two(two_launcher),
    }
    if set(adapters) != set(protocol.BACKENDS):
        raise AssertionError("Adapter role set differs from prospective design")
    return adapters


def validate_expected_codegen(identity, name):
    if name not in EXPECTED_CODEGEN or (not isinstance(identity, Mapping)
            or set(identity) != {"num_warps", "n_regs", "n_spills", "cubin_sha256"}
            or type(identity["num_warps"]) is not int
            or type(identity["n_regs"]) is not int
            or type(identity["n_spills"]) is not int
            or identity != dict(EXPECTED_CODEGEN[name])):
        raise ValueError("Expected original Triton codegen identity differs for " + name)
    return MappingProxyType(dict(identity))


def validate_compiled_codegen(compiled, name):
    """Validate a just-launched candidate result before graph acceptance."""
    if name not in EXPECTED_CODEGEN:
        raise ValueError("Unknown original Triton backend")
    expected = EXPECTED_CODEGEN[name]
    metadata = getattr(compiled, "metadata", None)
    cubin = getattr(compiled, "asm", {}).get("cubin") if isinstance(getattr(compiled, "asm", None), dict) else None
    observed_warps = getattr(metadata, "num_warps", None)
    observed_regs = getattr(compiled, "n_regs", None)
    observed_spills = getattr(compiled, "n_spills", None)
    if isinstance(cubin, str):
        cubin_bytes = cubin.encode()
    elif isinstance(cubin, (bytes, bytearray, memoryview)):
        cubin_bytes = bytes(cubin)
    else:
        raise ValueError("Compiled Triton result lacks cubin bytes")
    actual = {
        "num_warps": observed_warps,
        "n_regs": observed_regs,
        "n_spills": observed_spills,
        "cubin_sha256": hashlib.sha256(cubin_bytes).hexdigest(),
    }
    if any(type(actual[field]) is not int for field in ("num_warps", "n_regs", "n_spills")):
        raise RuntimeError("Compiled Triton resource metadata must use exact integer values")
    if actual != expected:
        raise RuntimeError("Compiled Triton identity/resources differ from the qualified original")
    return actual


def _span(tensor):
    data_ptr = getattr(tensor, "data_ptr", None)
    numel = getattr(tensor, "numel", None)
    element_size = getattr(tensor, "element_size", None)
    if not all(callable(value) for value in (data_ptr, numel, element_size)):
        raise TypeError("Output binding must expose tensor pointer and capacity methods")
    start, count, size = data_ptr(), numel(), element_size()
    if any(type(value) is not int or value <= 0 for value in (start, count, size)):
        raise ValueError("Output binding has an invalid pointer or capacity")
    expected_elements = 1152 * protocol.FULL_ROWS * protocol.WIDTH
    if count != expected_elements or size != protocol.ELEMENT_BYTES:
        raise ValueError("Output binding must be exactly 1152x2048x4096 BF16 elements")
    return start, start + count * size


def validate_capture_bindings(timed_by_backend, common_pair, reference_pair):
    """Require common ordered timed objects and separate nonoverlapping reference.

    Uses object identity plus byte ranges so a reconstructed wrapper with the
    same values or partially overlapping tensor views cannot masquerade as the
    same captured addresses. Real graph pointer inspection remains necessary.
    """
    if not isinstance(timed_by_backend, dict) or set(timed_by_backend) != set(protocol.BACKENDS):
        raise ValueError("Captured timed backend role set differs")
    for label, pair in (("Common timed", common_pair), ("Untimed reference", reference_pair)):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(label + " role must contain two outputs")
        if pair[0] is pair[1]:
            raise ValueError(label + " outputs alias by object identity")
    for name in protocol.BACKENDS:
        pair = timed_by_backend[name]
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                or any(pair[index] is not common_pair[index] for index in range(2))):
            raise ValueError("All timed backends must bind the identical ordered output objects")
    if any(value is ref for value in common_pair for ref in reference_pair):
        raise ValueError("Timed and reference outputs must use separate tensor objects")
    spans = [_span(value) for value in (*common_pair, *reference_pair)]
    ordered = sorted(spans)
    if any(right_start < left_end for (_, left_end), (right_start, _) in zip(ordered, ordered[1:])):
        raise ValueError("Timed/reference output tensor address ranges overlap")
    return True


def validate_period_snapshots(before, after, source_before, source_after, pointers_before, pointers_after):
    """Require per-backend full-row comparisons and one preserved end-guard row.

    A future runtime supplies observed counters for both outputs on each
    backend, separately before and after every period. This pure contract does
    not produce those observations.
    """
    if source_before != source_after or pointers_before != pointers_after:
        raise ValueError("Period source hashes or tensor pointers changed")
    for phase, snapshots in (("before", before), ("after", after)):
        if not isinstance(snapshots, dict) or set(snapshots) != set(protocol.BACKENDS):
            raise ValueError("Missing per-backend " + phase + " validation")
        for name in protocol.BACKENDS:
            result = snapshots[name]
            expected_fields = {"reference_role", "full_rows_compared", "normalized_mismatches",
                               "residual_mismatches", "tail_rows_compared", "tail_mismatches",
                               "guard_rows_per_output_checked", "guard_output_buffers_checked",
                               "guard_slots_checked", "guard_mismatches",
                               "active_prefix_reset_verified"}
            if not isinstance(result, dict) or set(result) != expected_fields:
                raise ValueError("Malformed " + phase + " validation for " + name)
            if (result["reference_role"] != "untimed_qualified_cpp"
                    or result["full_rows_compared"] != 2048
                    or result["tail_rows_compared"] != 2048 - protocol.ROWS
                    or result["guard_rows_per_output_checked"] != protocol.GUARD_ROWS
                    or result["guard_output_buffers_checked"] != 4
                    or result["guard_slots_checked"] != max(protocol.POOLS)
                    or result["active_prefix_reset_verified"] is not True
                    or type(result["normalized_mismatches"]) is not int
                    or type(result["residual_mismatches"]) is not int
                    or type(result["tail_mismatches"]) is not int
                    or type(result["guard_mismatches"]) is not int
                    or result["normalized_mismatches"] != 0
                    or result["residual_mismatches"] != 0
                    or result["tail_mismatches"] != 0 or result["guard_mismatches"] != 0):
                raise ValueError("Full-output or 512-prefix tail validation failed for " + name + " " + phase)
    return True
