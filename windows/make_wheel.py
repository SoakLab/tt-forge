# SPDX-FileCopyrightText: (c) 2026 Luxlith
#
# SPDX-License-Identifier: Apache-2.0
"""Packs tt_forge and the two programs of tt-mlir that it runs into a wheel.

  python windows\\make_wheel.py <tt-mlir folder> <its build folder> <its toolchain folder> <output folder>
"""
import base64
import hashlib
import pathlib
import sys
import zipfile

VERSION = "0.1.0+windows1"
ROOT = pathlib.Path(__file__).resolve().parents[1]
METADATA = f"""Metadata-Version: 2.1
Name: tt-forge-windows
Version: {VERSION}
Summary: Runs PyTorch, JAX and ONNX models on Tenstorrent cards on Windows
Home-page: https://github.com/luxlith/tt-forge
License: Apache-2.0
Requires-Python: >=3.11
Requires-Dist: ttnn==0.81.0.dev20261017+windows2
Requires-Dist: torch
Requires-Dist: torch-mlir
Provides-Extra: jax
Requires-Dist: jax; extra == "jax"
Provides-Extra: onnx
Requires-Dist: onnx; extra == "onnx"
Description-Content-Type: text/markdown

"""


def licences(mlir, toolchain):
    """The programs contain code of these projects."""
    sources = toolchain / "src"
    found = {"tt-mlir": mlir / "LICENSE", "tt-forge": ROOT / "LICENSE"}
    for name in ("llvm-project", "stablehlo", "shardy", "flatbuffers"):
        found[name] = next(p for p in sorted((sources / name).glob("LICENSE*")) if p.is_file())
    return {f"{name}/{path.name}": path.read_bytes() for name, path in found.items()}


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    mlir, build, toolchain, out = (pathlib.Path(p).resolve() for p in sys.argv[1:])
    package = ROOT / "windows" / "tt_forge"
    files = {f"tt_forge/{p.name}": p.read_bytes() for p in sorted(package.glob("*.py"))}
    files["tt_forge/ttir_cpu.py"] = (mlir / "tools/tt-alchemist/templates/python/local/ttir_cpu.py").read_bytes()
    for name in ("ttmlir-opt.exe", "ttmlir-translate.exe"):
        files[f"tt_forge/bin/{name}"] = (build / "bin" / name).read_bytes()
    info = f"tt_forge_windows-{VERSION}.dist-info"
    files |= {f"{info}/licenses/{name}": data for name, data in licences(mlir, toolchain).items()}
    files[f"{info}/METADATA"] = METADATA.encode() + (ROOT / "windows" / "README.md").read_bytes()
    files[f"{info}/WHEEL"] = b"Wheel-Version: 1.0\nGenerator: make_wheel\nRoot-Is-Purelib: false\nTag: py3-none-win_amd64\n"
    files[f"{info}/entry_points.txt"] = b"[torch_dynamo_backends]\ntt = tt_forge:torch_backend\n"
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"tt_forge_windows-{VERSION}-py3-none-win_amd64.whl"
    record = ""
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as wheel:
        for name, data in files.items():
            wheel.writestr(name, data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            record += f"{name},sha256={digest},{len(data)}\n"
        wheel.writestr(f"{info}/RECORD", record + f"{info}/RECORD,,\n")
    print(target)


if __name__ == "__main__":
    main()
