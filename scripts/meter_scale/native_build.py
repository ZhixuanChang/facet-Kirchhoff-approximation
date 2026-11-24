"""Build the broadband summation adapter inside an explicit scratch directory."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess


def locate_nvcc() -> Path:
    """Return nvcc.exe from NVCC, PATH or CUDA_PATH, in that order."""
    override = os.environ.get("NVCC")
    if override:
        return Path(override)
    on_path = shutil.which("nvcc")
    if on_path:
        return Path(on_path)
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path and (Path(cuda_path)/"bin"/"nvcc.exe").is_file():
        return Path(cuda_path)/"bin"/"nvcc.exe"
    raise SystemExit("nvcc not found; set NVCC or CUDA_PATH")


def locate_vcvars() -> Path:
    """Return vcvars64.bat from VCVARS64 or the latest Visual Studio with C++ tools."""
    override = os.environ.get("VCVARS64")
    if override:
        return Path(override)
    vswhere = Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)"))/"Microsoft Visual Studio/Installer/vswhere.exe"
    installation = subprocess.check_output([str(vswhere), "-latest", "-products", "*", "-requires",
        "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"], text=True).strip()
    if not installation:
        raise SystemExit("Visual Studio C++ build tools not found; set VCVARS64")
    return Path(installation)/"VC/Auxiliary/Build/vcvars64.bat"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--fp64",action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    compiler = locate_nvcc()
    vcvars = locate_vcvars()
    source = Path(__file__).with_name("native_broadband.cu").resolve()
    precision="-DMETER_FP64" if args.fp64 else ""
    command = f'call "{vcvars}" && "{compiler}" {precision} -arch=sm_86 -O3 -shared -o broadband.dll "{source}"'
    subprocess.run(command, cwd=args.out, shell=True, check=True)


if __name__ == "__main__":
    main()
