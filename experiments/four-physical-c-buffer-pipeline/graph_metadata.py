"""Bounded CUDA-graph inspection. Never captures work or loads a new libcudart."""
import ctypes
import hashlib
import json
import os
from pathlib import Path

KERNEL_NODE_TYPE = 0


class GraphInspectionError(RuntimeError):
    def __init__(self, message, observation):
        self.observation = observation
        super().__init__(message)


def validate_snapshot(nodes, types, edges, *, expected_nodes=2304, maximum_nodes=10000):
    """Pure CPU validation, independent of opaque handle enumeration order."""
    if (type(expected_nodes) is not int or not 0 < expected_nodes <= maximum_nodes
            or not isinstance(nodes, list) or len(nodes) != expected_nodes
            or len(nodes) > maximum_nodes or any(type(node) is not int or node <= 0 for node in nodes)
            or len(set(nodes)) != len(nodes) or len(types) != len(nodes)
            or any(type(kind) is not int or kind != KERNEL_NODE_TYPE for kind in types)
            or len(edges) != expected_nodes - 1 or len(edges) > maximum_nodes):
        raise ValueError("Graph must contain the bounded expected kernel-node count")
    index = {node: position for position, node in enumerate(nodes)}
    outgoing, incoming, adjacency = [0] * len(nodes), [0] * len(nodes), [[] for _ in nodes]
    normalized, seen_edges = [], set()
    for edge in edges:
        if (not isinstance(edge, (list, tuple)) or len(edge) != 2
                or any(type(value) is not int or value not in index for value in edge)
                or edge[0] == edge[1] or tuple(edge) in seen_edges):
            raise ValueError("Graph edge is unknown, duplicated or self-referential")
        seen_edges.add(tuple(edge))
        source, target = index[edge[0]], index[edge[1]]
        normalized.append([source, target])
        outgoing[source] += 1
        incoming[target] += 1
        adjacency[source].append(target)
    starts = [index for index, degree in enumerate(incoming) if degree == 0]
    if len(starts) != 1:
        raise ValueError("Graph does not have exactly one serial head")
    visited, visited_set, current = [], set(), starts[0]
    while current not in visited_set:
        visited.append(current)
        visited_set.add(current)
        if outgoing[current] == 0:
            break
        if outgoing[current] != 1:
            raise ValueError("Graph branches instead of forming a serial chain")
        current = adjacency[current][0]
    if (len(visited) != len(nodes) or outgoing[current] != 0
            or any(incoming[value] != (0 if value == starts[0] else 1) for value in range(len(nodes)))
            or any(outgoing[value] != (0 if value == current else 1) for value in range(len(nodes)))):
        raise ValueError("Graph is disconnected, cyclic or not one serial chain")
    geometry = dict(node_types=[0] * len(nodes), chain_edges=[[i, i + 1] for i in range(len(nodes) - 1)])
    fingerprint = hashlib.sha256(json.dumps(geometry, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return dict(node_count=len(nodes), edge_count=len(edges), kernel_node_count=len(nodes),
                single_serial_chain=True, node_type_counts={"0": len(nodes)},
                canonical_geometry_sha256=fingerprint, nodes=nodes, node_types=types,
                edges_by_node_index=normalized)


def mapped_cudart_path(maps_path=Path("/proc/self/maps")):
    paths = set()
    for line in maps_path.read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith("/") and Path(fields[5]).name.startswith("libcudart.so.12"):
            paths.add(str(Path(fields[5]).resolve()))
    if len(paths) != 1:
        raise RuntimeError("Expected one already-mapped libcudart.so.12 pathname")
    path = next(iter(paths))
    if "/stubs/" in path:
        raise RuntimeError("CUDA stub mapping is outside graph inspection")
    return path


def graph_metadata(raw_graph, *, cudart_path=None, expected_nodes=2304, expected_edges=2303,
                   kernel_node_type=0, maximum_nodes=10000):
    if type(raw_graph) is not int or raw_graph <= 0:
        raise ValueError("A nonzero raw CUDA graph integer handle is required")
    if expected_edges != expected_nodes - 1 or kernel_node_type != 0:
        raise ValueError("Only the registered kernel-only serial-chain geometry is supported")
    observation = dict(raw_graph_handle=raw_graph, library_loaded_by_helper=False, api_calls=[])
    try:
        path = cudart_path or mapped_cudart_path()
        if not getattr(os, "RTLD_NOLOAD", 0) or "/stubs/" in path:
            raise RuntimeError("RTLD_NOLOAD and a non-stub mapped runtime are required")
        observation["cudart_path"] = path
        lib = ctypes.CDLL(path, mode=os.RTLD_NOLOAD | getattr(os, "RTLD_NOW", 2))
        pointer, size = ctypes.c_void_p, ctypes.c_size_t
        signatures = {
            "cudaGraphGetNodes": [pointer, ctypes.POINTER(pointer), ctypes.POINTER(size)],
            "cudaGraphNodeGetType": [pointer, ctypes.POINTER(ctypes.c_int)],
            "cudaGraphGetEdges": [pointer, ctypes.POINTER(pointer), ctypes.POINTER(pointer), ctypes.POINTER(size)],
            "cudaRuntimeGetVersion": [ctypes.POINTER(ctypes.c_int)],
        }
        for name, arguments in signatures.items():
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = arguments, ctypes.c_int
        def invoke(name, phase, *arguments):
            status = int(getattr(lib, name)(*arguments))
            observation["api_calls"].append(dict(function=name, phase=phase, status=status))
            if status:
                raise RuntimeError(name + "(" + phase + ") failed with status " + str(status))
        version = ctypes.c_int()
        invoke("cudaRuntimeGetVersion", "version", ctypes.byref(version))
        observation["runtime_version"] = version.value
        graph, count = pointer(raw_graph), size(0)
        invoke("cudaGraphGetNodes", "count", graph, None, ctypes.byref(count))
        observation["reported_node_count"] = count.value
        if not 0 < count.value <= maximum_nodes:
            raise RuntimeError("Graph node count exceeds the bounded inspection limit")
        allocated = count.value
        handles = (pointer * allocated)()
        invoke("cudaGraphGetNodes", "data", graph, handles, ctypes.byref(count))
        if count.value != allocated:
            raise RuntimeError("Graph changed during node inspection")
        nodes, types, statuses = [int(value or 0) for value in handles], [], []
        for handle in nodes:
            kind = ctypes.c_int(-1)
            status = int(lib.cudaGraphNodeGetType(pointer(handle), ctypes.byref(kind)))
            statuses.append(status)
            if status:
                observation["node_type_query_statuses"] = statuses
                raise RuntimeError("cudaGraphNodeGetType failed with status " + str(status))
            types.append(kind.value)
        observation["node_type_query_statuses"] = statuses
        edge_count = size()
        invoke("cudaGraphGetEdges", "count", graph, None, None, ctypes.byref(edge_count))
        observation["reported_edge_count"] = edge_count.value
        if edge_count.value > maximum_nodes:
            raise RuntimeError("Graph edge count exceeds the bounded inspection limit")
        allocated_edges = edge_count.value
        sources, targets = (pointer * allocated_edges)(), (pointer * allocated_edges)()
        invoke("cudaGraphGetEdges", "data", graph, sources, targets, ctypes.byref(edge_count))
        if edge_count.value != allocated_edges:
            raise RuntimeError("Graph changed during edge inspection")
        edges = [[int(left or 0), int(right or 0)] for left, right in zip(sources, targets)]
        observation.update(validate_snapshot(nodes, types, edges, expected_nodes=expected_nodes, maximum_nodes=maximum_nodes))
        observation.update(status="validated", scope="CUDA graph API topology only; no trace or hardware performance counter")
        return observation
    except (OSError, AttributeError, RuntimeError, ValueError) as exc:
        observation.update(status="inspection_failed", reason=type(exc).__name__ + ": " + str(exc))
        raise GraphInspectionError(str(exc), observation) from exc
