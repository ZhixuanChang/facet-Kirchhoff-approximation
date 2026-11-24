#include "probe.hpp"
#include <cuda_runtime.h>
#include <stdexcept>

namespace muss {
namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
__global__ void smoke_kernel(int value, int* result) {
    if (threadIdx.x == 0 && blockIdx.x == 0) result[0] = value * value;
}
}

ProbeInfo probe_device() {
    int device = 0, version = 0;
    check(cudaGetDevice(&device));
    check(cudaRuntimeGetVersion(&version));
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device));
    int* output = nullptr;
    check(cudaMalloc(&output, sizeof(int)));
    int host = 0;
    try {
        smoke_kernel<<<1, 1>>>(7, output);
        check(cudaGetLastError());
        check(cudaMemcpy(&host, output, sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaFree(output));
    } catch (...) {
        cudaFree(output);
        throw;
    }
    return {properties.name, properties.major, properties.minor, version, host == 49};
}
}
