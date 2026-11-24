"""Lazy loading for the explicitly selected optional native CUDA backend."""
from __future__ import annotations
import importlib
import json
import os
from pathlib import Path

_native_module = None
_dll_handles = []


def load_native():
    global _native_module
    if _native_module is not None:
        return _native_module
    manifest_path = Path(__file__).with_name('_sim_cuda_cpp_build.json')
    try:
        if os.name == 'nt' and not _dll_handles and manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            for directory in manifest.get('dll_directories', []):
                _dll_handles.append(os.add_dll_directory(directory))
        _native_module = importlib.import_module('muss.sim._sim_cuda_cpp_native')
    except (ImportError, OSError, ValueError) as exc:
        raise RuntimeError(
            'CUDA C++ backend unavailable; explicitly build the optional native extension '
            'with this checkout\'s .venv and verify its CUDA runtime dependencies'
        ) from exc
    return _native_module


def native_build_info():
    info = dict(load_native().build_info())
    manifest_path = Path(__file__).with_name('_sim_cuda_cpp_build.json')
    if manifest_path.is_file():
        info.update(json.loads(manifest_path.read_text(encoding='utf-8')))
    return info
