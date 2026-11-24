"""Explicit optional CMake build using this checkout's uv-managed Python."""
from __future__ import annotations
import argparse
import json
import hashlib
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
from importlib.machinery import EXTENSION_SUFFIXES

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / 'build' / 'cuda_cpp'
EXTENSION_DIR = ROOT / 'src' / 'muss' / 'sim'
MSVC_PREFIX_MARKER = b'MUSS_MSVC_INCLUDE_PREFIX_PLACEHOLDER'


def patch_msvc_dependency_prefix(build_directory: Path, prefix: bytes) -> None:
    """Keep non-UTF-8 compiler output out of CMake's UTF-8 generator streams."""
    rules = build_directory / 'CMakeFiles' / 'rules.ninja'
    content = rules.read_bytes()
    if not prefix or b'\n' in prefix or b'\r' in prefix or MSVC_PREFIX_MARKER not in content:
        raise RuntimeError('Cannot verify generated MSVC dependency prefix')
    rules.write_bytes(content.replace(MSVC_PREFIX_MARKER, prefix))


def cmake_arguments(toolkit: Path, arch: str, config: str, test_hooks: bool) -> list[str]:
    expected = ROOT / '.venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if Path(sys.executable).resolve() != expected.resolve():
        raise RuntimeError('Build with this checkout\'s uv-managed .venv interpreter')
    import pybind11
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    cuda_compiler = toolkit / 'bin' / ('nvcc.exe' if os.name == 'nt' else 'nvcc')
    return [
        '-S', str(ROOT / 'native'), '-B', str(BUILD), '-G', 'Ninja',
        f'-DPython_EXECUTABLE={Path(sys.executable).as_posix()}',
        f'-Dpybind11_DIR={Path(pybind11.get_cmake_dir()).as_posix()}',
        f'-DCUDAToolkit_ROOT={toolkit.as_posix()}',
        f'-DCMAKE_CUDA_COMPILER={cuda_compiler.as_posix()}',
        f'-DCMAKE_CUDA_ARCHITECTURES={arch}', f'-DCMAKE_BUILD_TYPE={config}',
        f'-DMUSS_EXTENSION_DIRECTORY={EXTENSION_DIR.as_posix()}',
        f'-DMUSS_SOURCE_REVISION={revision}',
        f'-DMUSS_CPP_TEST_HOOKS={"ON" if test_hooks else "OFF"}',
    ]


def compiler_environment(toolset: str | None = None) -> dict[str, str]:
    env = {key.upper(): value for key, value in os.environ.items()}
    env['VSLANG'] = '1033'
    if os.name != 'nt' or (shutil.which('cl.exe') and toolset is None):
        return env
    vswhere = Path(os.environ.get('ProgramFiles(x86)', 'C:/Program Files (x86)')) / 'Microsoft Visual Studio/Installer/vswhere.exe'
    installation = subprocess.check_output([
        str(vswhere), '-latest', '-products', '*', '-requires',
        'Microsoft.VisualStudio.Component.VC.Tools.x86.x64', '-property', 'installationPath',
    ], text=True).strip()
    if not installation:
        raise RuntimeError('An MSVC x64 compiler installation is required')
    vcvars = Path(installation) / 'VC/Auxiliary/Build/vcvars64.bat'
    if '"' in str(vcvars):
        raise RuntimeError('Unsupported compiler setup path')
    if toolset is not None and not re.fullmatch(r'[0-9]+\.[0-9]+',toolset):
        raise RuntimeError('Invalid MSVC toolset version')
    selection = f' -vcvars_ver={toolset}' if toolset else ''
    setup = subprocess.run(
        f'cmd.exe /d /s /c "call "{vcvars}"{selection} >nul && set"',
        check=True, capture_output=True, text=True, env=env,
    )
    for line in setup.stdout.splitlines():
        if '=' in line and not line.startswith('='):
            key, value = line.split('=', 1)
            env[key.upper()] = value
    return env


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--toolkit', type=Path, required=True)
    parser.add_argument('--arch', default='86')
    parser.add_argument('--config', choices=['Release', 'RelWithDebInfo', 'Debug'], default='Release')
    parser.add_argument('--test-hooks', action='store_true')
    parser.add_argument('--msvc-toolset', help='Explicit installed toolset, for example 14.29')
    args = parser.parse_args()
    toolkit = args.toolkit.resolve()
    if not args.arch.isdigit():
        parser.error('--arch must be a numeric CUDA architecture')
    arguments = cmake_arguments(toolkit, args.arch, args.config, args.test_hooks)
    native_inputs=sorted(p for p in (ROOT/'native').rglob('*') if p.is_file() and p.suffix in ('.txt','.cpp','.cu','.hpp','.cuh'))
    source_hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in native_inputs}
    env = compiler_environment(args.msvc_toolset)
    tools_dir = Path(sys.executable).parent
    cmake = shutil.which('cmake', path=str(tools_dir)) or shutil.which('cmake', path=env.get('PATH'))
    ninja = shutil.which('ninja', path=str(tools_dir)) or shutil.which('ninja', path=env.get('PATH'))
    if not cmake or not ninja:
        raise RuntimeError('Install the optional cuda-cpp-build dependency group')
    arguments.append(f'-DCMAKE_MAKE_PROGRAM={Path(ninja).as_posix()}')
    BUILD.mkdir(parents=True, exist_ok=True)
    dependency_prefix = None
    if os.name == 'nt':
        # CMake can decode localized /showIncludes output with the wrong code
        # page. Preserve the compiler's actual prefix bytes for Ninja's parser.
        header = BUILD / 'muss_dependency_probe.hpp'
        source = BUILD / 'muss_dependency_probe.cpp'
        header.write_text('// Native dependency tracking probe\n', encoding='utf-8')
        source.write_text(f'#include "{header.as_posix()}"\n', encoding='utf-8')
        compiler = shutil.which('cl.exe', path=env.get('PATH'))
        arguments.extend([f'-DCMAKE_CXX_COMPILER={Path(compiler).as_posix()}',
                          f'-DCMAKE_CUDA_HOST_COMPILER={Path(compiler).as_posix()}'])
        probe = subprocess.run([compiler, '/nologo', '/Zs', '/showIncludes', str(source)], env=env, capture_output=True, check=True)
        prefix = None
        for line in probe.stdout.splitlines():
            if header.name.encode('ascii') in line:
                match = re.search(rb'[A-Za-z]:[\\/]', line)
                if match:
                    prefix = line[:match.start()].rstrip() + b' '
                    break
        if prefix is None:
            raise RuntimeError('Cannot verify MSVC header dependency tracking')
        prefix_file = BUILD / 'msvc_include_prefix.bin'
        prefix_file.write_bytes(prefix)
        # CMake 4.4 silently omits rules.ninja when its generator stream
        # contains a localized non-UTF-8 prefix. Generate an ASCII marker,
        # then substitute the exact compiler bytes for Ninja's CL parser.
        marker_file = BUILD / 'msvc_include_prefix_marker.txt'
        marker_file.write_bytes(MSVC_PREFIX_MARKER)
        dependency_prefix = prefix
        arguments.append(f'-DMUSS_MSVC_INCLUDE_PREFIX={marker_file.as_posix()}')
    subprocess.run([cmake, '--fresh', *arguments], cwd=ROOT, env=env, check=True)
    if dependency_prefix is not None:
        patch_msvc_dependency_prefix(BUILD, dependency_prefix)
    subprocess.run([cmake, '--build', str(BUILD), '--config', args.config, '--clean-first', '--parallel', '4'], cwd=ROOT, env=env, check=True)
    if source_hashes!={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in native_inputs}:
        raise RuntimeError('Native source changed during compilation; rebuild before use')
    dll_dirs = [p.resolve() for p in (toolkit / 'bin' / 'x64', toolkit / 'bin') if p.is_dir()]
    manifest = {
        'python_executable': sys.executable, 'toolkit': str(toolkit),
        'dll_directories': [str(p) for p in dll_dirs], 'architecture': args.arch,
        'configuration': args.config, 'test_hooks': args.test_hooks,
        'msvc_toolset': args.msvc_toolset,
        'msvc_dependency_prefix_hex': None if dependency_prefix is None else dependency_prefix.hex(),
        'native_source_sha256':source_hashes,
        'source_dirty':bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip()),
        'source_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'cmake_version': subprocess.check_output([cmake, '--version'], text=True).splitlines()[0],
        'nvcc_version': subprocess.check_output([str(toolkit / 'bin' / ('nvcc.exe' if os.name == 'nt' else 'nvcc')), '--version'], text=True),
    }
    binary = next((EXTENSION_DIR / ('_sim_cuda_cpp_native'+suffix) for suffix in EXTENSION_SUFFIXES
                   if (EXTENSION_DIR / ('_sim_cuda_cpp_native'+suffix)).is_file()), None)
    if binary is None:
        raise RuntimeError('Native build did not produce an importable extension')
    manifest['extension_binary'] = binary.name
    manifest['extension_sha256'] = hashlib.sha256(binary.read_bytes()).hexdigest()
    (EXTENSION_DIR / '_sim_cuda_cpp_build.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Built native extension for {sys.executable}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
