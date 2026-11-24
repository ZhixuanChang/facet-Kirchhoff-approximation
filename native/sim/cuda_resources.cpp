#include "cuda_resources.hpp"

namespace muss {
std::atomic<std::size_t> live_allocations{0},live_streams{0},live_fft_plans{0};
static thread_local std::string failure_stage;
static thread_local int failure_after=0;
void set_failure(std::string stage,int after) {
    if (!stage.empty() && stage!="upload" && stage!="execute" && stage!="fft_plan" && stage!="geometry" && stage!="edge_prepare")
        throw std::invalid_argument("Unknown native failure stage");
    if (after<1) throw std::invalid_argument("Failure count must be positive");
    failure_stage=std::move(stage); failure_after=after;
}
void test_failure(const char* stage) {
#if MUSS_CPP_TEST_HOOKS
    if (failure_stage==stage && --failure_after==0) {
        failure_stage.clear();
        throw std::runtime_error(std::string("injected native failure: ")+stage);
    }
#endif
}
void cuda_check(cudaError_t status,const char* op) {
    if (status==cudaErrorMemoryAllocation) throw AllocationError(std::string(op)+": "+cudaGetErrorString(status));
    if (status!=cudaSuccess) throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(status));
}
void driver_check(CUresult status,const char* op) {
    if (status==CUDA_ERROR_OUT_OF_MEMORY) throw AllocationError(std::string(op)+": CUDA driver allocation failed");
    if (status!=CUDA_SUCCESS) throw std::runtime_error(std::string(op)+": driver error "+std::to_string(status));
}
void fft_check(cufftResult status,const char* op) {
    if (status==CUFFT_ALLOC_FAILED) throw AllocationError(std::string(op)+": cuFFT allocation failed");
    if (status!=CUFFT_SUCCESS) throw std::runtime_error(std::string(op)+": cuFFT error "+std::to_string(status));
}
DeviceContext::DeviceContext() {
    cuda_check(cudaFree(nullptr),"initialize CUDA context");
    cuda_check(cudaGetDevice(&device),"get CUDA device");
    driver_check(cuCtxGetCurrent(&context),"get CUDA context");
    if (!context) throw std::runtime_error("No active CUDA context");
}
void DeviceContext::validate() const {
    CUcontext current{};
    driver_check(cuCtxGetCurrent(&current),"get current CUDA context");
    if (current!=context) throw std::runtime_error("CUDA handle belongs to another device/context");
}
ContextScope::ContextScope(const DeviceContext& owner) noexcept {
    CUcontext current{};
    if (cuCtxGetCurrent(&current)==CUDA_SUCCESS && current!=owner.context)
        pushed=cuCtxPushCurrent(owner.context)==CUDA_SUCCESS;
}
ContextScope::~ContextScope() { if (pushed) { CUcontext old{}; cuCtxPopCurrent(&old); } }
OwnedStream::OwnedStream(std::shared_ptr<DeviceContext> c):context_(std::move(c)) {
    cuda_check(cudaStreamCreateWithFlags(&stream_,cudaStreamNonBlocking),"create native stream");
    ++live_streams;
}
OwnedStream::~OwnedStream() { if(stream_) { ContextScope scope(*context_); cudaStreamDestroy(stream_); --live_streams; } }
DeviceBuffer::DeviceBuffer(std::shared_ptr<DeviceContext> c,std::size_t bytes):context_(std::move(c)),bytes_(bytes) {
    if(bytes_) { cuda_check(cudaMalloc(&data_,bytes_),"allocate native workspace"); ++live_allocations; }
}
DeviceBuffer::~DeviceBuffer() { if(data_) { ContextScope scope(*context_); cudaFree(data_); --live_allocations; } }
OwnedFFT::OwnedFFT(std::shared_ptr<DeviceContext> c):context_(std::move(c)) {
    fft_check(cufftCreate(&handle_),"create FFT plan"); ++live_fft_plans;
    try { fft_check(cufftSetAutoAllocation(handle_,0),"disable automatic FFT allocation"); test_failure("fft_plan"); }
    catch(...) { cufftDestroy(handle_); --live_fft_plans; handle_=0; throw; }
}
OwnedFFT::~OwnedFFT() { if(handle_) { ContextScope scope(*context_); cufftDestroy(handle_); --live_fft_plans; } }
}
