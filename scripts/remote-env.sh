#!/usr/bin/env bash
# Source this file on the benchmark host before running a project job.
export MUSS_FACET_ROOT="${MUSS_FACET_ROOT:-$HOME/muss-facet-v2}"
export MUSS_ROOT="$MUSS_FACET_ROOT/muss"
export BEMPP_BENCH_OUT="${BEMPP_BENCH_OUT:-$MUSS_FACET_ROOT/bempp-benchmark}"
export MUSS_BENCH_OUT="${MUSS_BENCH_OUT:-$MUSS_FACET_ROOT/muss-benchmark}"
export CUDA_HOME="$MUSS_FACET_ROOT/cuda-kit"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$MUSS_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
