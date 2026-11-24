cmake_minimum_required(VERSION 3.31.10)
project(muss_sim_cuda_cpp LANGUAGES CXX CUDA)
if(MSVC AND EXISTS "${MUSS_MSVC_INCLUDE_PREFIX}")
    file(READ "${MUSS_MSVC_INCLUDE_PREFIX}" CMAKE_CL_SHOWINCLUDES_PREFIX)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
option(MUSS_CPP_TEST_HOOKS "Enable private failure diagnostics" OFF)

set(PYBIND11_FINDPYTHON ON)
find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)

pybind11_add_module(_sim_cuda_cpp_native NO_EXTRAS sim/bindings.cpp sim/probe.cu
    sim/cuda_resources.cpp
    sim/layered_v2_bindings.cpp sim/layered_v2_plan.cpp sim/layered_v2_workspace.cpp sim/layered_v2_bvh.cpp)
function(muss_v2_cuda_sources)
    target_sources(_sim_cuda_cpp_native PRIVATE ${ARGN})
    set_source_files_properties(${ARGN} PROPERTIES COMPILE_OPTIONS "--fmad=false;--ftz=false;--prec-div=true;--prec-sqrt=true")
endfunction()
muss_v2_cuda_sources(sim/layered_v2_rays.cu sim/layered_v2_visibility.cu)
muss_v2_cuda_sources(sim/layered_v2_surface.cu sim/layered_v2_edges.cu sim/layered_v2_spectral.cu)
muss_v2_cuda_sources(sim/layered_v2_finish.cu)
muss_v2_cuda_sources(sim/layered_v2_background.cu)
muss_v2_cuda_sources(sim/layered_v2_spreading.cu)
set_source_files_properties(sim/probe.cu PROPERTIES COMPILE_OPTIONS "--fmad=true")
target_link_libraries(_sim_cuda_cpp_native PRIVATE CUDA::cudart CUDA::cuda_driver CUDA::cufft)
target_compile_definitions(_sim_cuda_cpp_native PRIVATE
    MUSS_PYTHON_EXECUTABLE="${Python_EXECUTABLE}"
    MUSS_SOURCE_REVISION="${MUSS_SOURCE_REVISION}"
    MUSS_ARCHITECTURE="${CMAKE_CUDA_ARCHITECTURES}"
    MUSS_CPP_TEST_HOOKS=$<BOOL:${MUSS_CPP_TEST_HOOKS}>)
set_target_properties(_sim_cuda_cpp_native PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
foreach(configuration DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set_target_properties(_sim_cuda_cpp_native PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY_${configuration} "${MUSS_EXTENSION_DIRECTORY}"
        RUNTIME_OUTPUT_DIRECTORY_${configuration} "${MUSS_EXTENSION_DIRECTORY}")
endforeach()
set_target_properties(_sim_cuda_cpp_native PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${MUSS_EXTENSION_DIRECTORY}"
    RUNTIME_OUTPUT_DIRECTORY "${MUSS_EXTENSION_DIRECTORY}")
