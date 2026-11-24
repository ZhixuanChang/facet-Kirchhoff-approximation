#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string>
#include "cuda_resources.hpp"
#include "probe.hpp"
#include "layered_v2_bindings.hpp"

namespace py = pybind11;
using namespace muss;

PYBIND11_MODULE(_sim_cuda_cpp_native, module) {
    bind_layered_v2(module);
    module.doc() = "Optional native CUDA backend for the layered facet V2 surface and edge simulation";
#if MUSS_CPP_TEST_HOOKS
    module.def("test_error_translation",[](std::string library,bool allocation) {
        if(library=="cuda") cuda_check(allocation?cudaErrorMemoryAllocation:cudaErrorInvalidValue,"test CUDA status");
        else if(library=="driver") driver_check(allocation?CUDA_ERROR_OUT_OF_MEMORY:CUDA_ERROR_INVALID_VALUE,"test driver status");
        else if(library=="cufft") fft_check(allocation?CUFFT_ALLOC_FAILED:CUFFT_EXEC_FAILED,"test cuFFT status");
        else throw std::invalid_argument("Unknown test error library");
    });
    module.def("test_in_foreign_context",[](py::function callback) {
        CUcontext previous{},foreign{};
        driver_check(cuCtxGetCurrent(&previous),"save test context");
        CUdevice device{};
        driver_check(cuDeviceGet(&device,0),"get test device");
#if CUDA_VERSION >= 13000
        driver_check(cuCtxCreate(&foreign,nullptr,0,device),"create foreign test context");
#else
        driver_check(cuCtxCreate(&foreign,0,device),"create foreign test context");
#endif
        struct Restore {
            CUcontext foreign,previous;
            ~Restore() { cuCtxDestroy(foreign); cuCtxSetCurrent(previous); }
        } restore{foreign,previous};
        callback();
        CUcontext current{};
        driver_check(cuCtxGetCurrent(&current),"read context after callback");
        return current==foreign;
    });
    module.def("debug_resource_counts",[] {
        py::dict d; d["allocations"]=live_allocations.load(); d["streams"]=live_streams.load(); d["fft_plans"]=live_fft_plans.load(); return d;
    });
    module.def("set_test_failure",[](py::object stage,int after) { set_failure(stage.is_none()?"":py::cast<std::string>(stage),after); },py::arg("stage"),py::kw_only(),py::arg("after")=1);
#endif
    module.def("probe", [] {
        muss::ProbeInfo result;
        {
            py::gil_scoped_release release;
            result = muss::probe_device();
        }
        py::dict out;
        out["device_name"] = result.device_name;
        out["compute_capability"] = py::make_tuple(result.major, result.minor);
        out["runtime_version"] = result.runtime_version;
        out["kernel_verified"] = result.kernel_verified;
        return out;
    });
    module.def("build_info", [] {
        py::dict out;
        out["python_executable"] = MUSS_PYTHON_EXECUTABLE;
        out["source_revision"] = MUSS_SOURCE_REVISION;
        out["architecture"] = MUSS_ARCHITECTURE;
        out["cuda_toolkit_version"] = CUDA_VERSION;
#ifdef _MSC_FULL_VER
        out["msvc_version"] = _MSC_FULL_VER;
#else
        out["cxx_compiler"] = __VERSION__;
#endif
        out["test_hooks"] = bool(MUSS_CPP_TEST_HOOKS);
        return out;
    });
}
