"""Read compute process state for the exact assigned GPU through NVML."""

import argparse
import json

import pynvml


def query(gpu_uuid):
    pynvml.nvmlInit()
    try:
        device = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
        name = pynvml.nvmlDeviceGetName(device)
        actual_uuid = pynvml.nvmlDeviceGetUUID(device)
        if "H100" not in name or actual_uuid != gpu_uuid:
            raise RuntimeError("The assigned H100 is not visible")
        processes = [{
            "pid": process.pid,
            "used_memory_bytes": process.usedGpuMemory,
        } for process in pynvml.nvmlDeviceGetComputeRunningProcesses(device)]
        return {"name": name, "uuid": actual_uuid, "processes": processes}
    finally:
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu_uuid")
    args = parser.parse_args()
    print(json.dumps(query(args.gpu_uuid), sort_keys=True))
