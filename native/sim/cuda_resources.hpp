#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cufft.h>
#include <atomic>
#include <memory>
#include <string>
#include <stdexcept>
#include <new>

namespace muss {
class AllocationError : public std::bad_alloc {
    std::string message_;
public:
    explicit AllocationError(std::string message):message_(std::move(message)) {}
    const char* what() const noexcept override { return message_.c_str(); }
};
void cuda_check(cudaError_t status, const char* operation);
void driver_check(CUresult status, const char* operation);
void fft_check(cufftResult status, const char* operation);
void test_failure(const char* stage);
extern std::atomic<std::size_t> live_allocations, live_streams, live_fft_plans;
void set_failure(std::string stage, int after);
struct DeviceContext {
    int device{};
    CUcontext context{};
    DeviceContext();
    void validate() const;
};
struct ContextScope {
    bool pushed=false;
    explicit ContextScope(const DeviceContext& context) noexcept;
    ~ContextScope();
};
class OwnedStream {
    std::shared_ptr<DeviceContext> context_;
    cudaStream_t stream_{};
public:
    explicit OwnedStream(std::shared_ptr<DeviceContext> context);
    ~OwnedStream();
    cudaStream_t get() const { return stream_; }
};
class DeviceBuffer {
    std::shared_ptr<DeviceContext> context_;
    void* data_{};
    std::size_t bytes_{};
public:
    DeviceBuffer(std::shared_ptr<DeviceContext> context, std::size_t bytes);
    ~DeviceBuffer();
    DeviceBuffer(const DeviceBuffer&)=delete;
    DeviceBuffer& operator=(const DeviceBuffer&)=delete;
    void* data() const { return data_; }
    std::size_t bytes() const { return bytes_; }
    template<class T> T* as() const { return static_cast<T*>(data_); }
};
class OwnedFFT {
    std::shared_ptr<DeviceContext> context_;
    cufftHandle handle_{};
public:
    explicit OwnedFFT(std::shared_ptr<DeviceContext> context);
    ~OwnedFFT();
    cufftHandle get() const { return handle_; }
};
}
