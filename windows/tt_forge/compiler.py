# SPDX-FileCopyrightText: (c) 2026 Luxlith
#
# SPDX-License-Identifier: Apache-2.0
"""Runs the two programs of tt-mlir that turn StableHLO into Python code for TT-NN."""
import os
import pathlib
import shutil
import subprocess
import tempfile

from .frontends import ENTRY

DEFAULTS = {
    "mock-system-desc-arch": "blackhole",
    # The generated code asks utils.load_tensor for its arguments and says which layout, type and memory each has to have.
    "load-input-tensors-from-disk": "true",
    # One module, and not a second one for what is computed once from the weights.
    "split-files": "false",
    # Large products are added up in parts. The sums stay in the memory of the core: on the way back into the registers they
    # would lose their lower bits each time, up to 0.7 % of the result of a convolution with 512 channels.
    "compute-cfg-packer-l1-acc": "true",
    # The fast exponential inside ttnn.softmax is up to 4 % off, the other one 0.3 %.
    "compute-cfg-math-approx-mode": "false",
}


def program(name):
    """From the package, from the folder in TT_FORGE_BIN, or from PATH."""
    for folder in (pathlib.Path(__file__).parent / "bin", os.environ.get("TT_FORGE_BIN")):
        if folder and (path := pathlib.Path(folder, name + ".exe")).is_file():
            return str(path)
    if path := shutil.which(name):
        return path
    raise FileNotFoundError(f"{name}.exe not found. Build it with windows\\build.cmd and put its folder into TT_FORGE_BIN.")


def to_python(text, kinds, options=()):
    """StableHLO text to the source of a Python module. `options` are those of tt-mlir's ttir-to-emitpy-pipeline."""
    options = {**DEFAULTS, "argument-types": f"{ENTRY}={','.join(kinds)}", **dict(options)}
    if not kinds:
        del options["argument-types"]
    pipeline = " ".join(f"{name}={value}" for name, value in options.items())
    with tempfile.TemporaryDirectory(prefix="ttf") as folder:
        source, lowered = pathlib.Path(folder, "in.mlir"), pathlib.Path(folder, "out.mlir")
        source.write_text(text, encoding="utf-8", newline="\n")
        _run("ttmlir-opt", "--stablehlo-to-ttir-pipeline", f"--ttir-to-emitpy-pipeline={pipeline}", source, "-o", lowered)
        return _run("ttmlir-translate", "--mlir-to-python", lowered)


def _run(name, *arguments):
    done = subprocess.run([program(name), *map(str, arguments)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode:
        raise RuntimeError(f"{name} failed with {done.returncode & 0xFFFFFFFF:#x}\n{done.stderr[:8000]}")
    return done.stdout
