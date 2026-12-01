#include <stddef.h>
#include <stdio.h>
#include <nvml.h>
#define API_OK(f) _Static_assert(_Generic(&(f),nvmlReturn_t (*)(nvmlDevice_t,unsigned int*,nvmlProcessInfo_t*):1,default:0),"API prototype differs")
API_OK(nvmlDeviceGetComputeRunningProcesses_v3);
API_OK(nvmlDeviceGetGraphicsRunningProcesses_v3);
API_OK(nvmlDeviceGetMPSComputeRunningProcesses_v3);
int main(void){printf("{\"size\":%zu,\"alignment\":%zu,\"pid\":%zu,\"usedGpuMemory\":%zu,\"gpuInstanceId\":%zu,\"computeInstanceId\":%zu,\"pointer_size\":%zu}\n",sizeof(nvmlProcessInfo_t),_Alignof(nvmlProcessInfo_t),offsetof(nvmlProcessInfo_t,pid),offsetof(nvmlProcessInfo_t,usedGpuMemory),offsetof(nvmlProcessInfo_t,gpuInstanceId),offsetof(nvmlProcessInfo_t,computeInstanceId),sizeof(void*));}
