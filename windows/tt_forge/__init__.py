# SPDX-FileCopyrightText: (c) 2026 Luxlith
#
# SPDX-License-Identifier: Apache-2.0
"""Runs models of PyTorch, JAX and ONNX on a Tenstorrent card, without rewriting them for TT-NN.

  torch.compile(model, backend="tt")      as with TT-Forge on Linux
  tt_forge.compile(model, args)           a torch.nn.Module, a JAX function or an onnx.ModelProto; `args` are example inputs
"""
import atexit
import builtins
import importlib
import re
import sys
import types

from . import compiler, frontends

_device = None


def device():
    """The card, opened at the first use and closed when Python ends."""
    global _device
    if _device is None:
        import ttnn

        # The size is the one that tt-mlir's own helper opens a card with.
        _device = ttnn.open_device(device_id=0, l1_small_size=1 << 16)
        atexit.register(ttnn.close_device, _device)
        grid = _device.compute_with_storage_grid_size()
        if grid.x < GRID[0] or grid.y < GRID[1]:
            raise RuntimeError(f"The programs are made for {GRID[0]}x{GRID[1]} cores, and this card has {grid.x}x{grid.y}")
    return _device


# What tt-mlir assumes of a Blackhole card (createDefaultBlackholeSystemDesc).
GRID = (11, 10)


class Program:
    """A compiled model. It takes and returns torch tensors. `source` is the generated Python code.

    `weights` are the values of the arguments of the kind "parameter". They go to the card once, at the first call.
    """

    def __init__(self, text, kinds, weights, options=(), device=None):
        self.source = compiler.to_python(text, kinds, options)
        self._device = device
        self._inputs = [i for i, kind in enumerate(kinds) if kind == "input"]
        self._values = dict(zip((i for i, kind in enumerate(kinds) if kind != "input"), weights, strict=True))
        self._module = self._load()
        self._on_card = None

    def __call__(self, *inputs):
        import ttnn

        self._values.update(zip(self._inputs, inputs, strict=True))
        code = self._module
        if hasattr(code, f"load_weights_for_{frontends.ENTRY}"):
            if self._on_card is None:
                self._on_card = getattr(code, f"load_weights_for_{frontends.ENTRY}")()
                self._values = {}
                self._values.update(zip(self._inputs, inputs, strict=True))
            arguments = [getattr(code, f"load_activations_for_{frontends.ENTRY}")(), self._on_card] if inputs else [self._on_card]
        elif hasattr(code, f"load_activations_for_{frontends.ENTRY}"):
            arguments = [getattr(code, f"load_activations_for_{frontends.ENTRY}")()]
        else:
            arguments = [getattr(code, f"load_inputs_for_{frontends.ENTRY}")()]
        results = getattr(code, frontends.ENTRY)(*arguments)
        results = results if isinstance(results, (list, tuple)) else [results]
        return [ttnn.to_torch(result) for result in results]

    def _load(self):
        helpers = types.ModuleType("utils")
        helpers.load_tensor = self._load_tensor
        helpers.DeviceGetter = types.SimpleNamespace(get_device=lambda mesh_shape=None, fabric_config=None: self._open())
        helpers.execute_cpu_hoisted_function = _on_the_computer
        module = types.ModuleType("tt_forge_program")
        # The generated code says "import utils" and "import ttir_cpu".
        own = {"utils": helpers, "ttir_cpu": importlib.import_module(".ttir_cpu", __name__)}
        before = {name: sys.modules.get(name) for name in own}
        sys.modules.update(own)
        try:
            exec(builtins.compile(self.source, "<tt_forge>", "exec"), module.__dict__)
        finally:
            for name, old in before.items():
                if old is None:
                    del sys.modules[name]
                else:
                    sys.modules[name] = old
        return module

    def _open(self):
        if self._device is None:
            self._device = device()
        return self._device

    def _load_tensor(self, path, layout, dtype, device, memory_config):
        """The generated code calls this for each argument. The number in `path` is its position."""
        import ttnn

        value = self._values[int(re.search(r"(\d+)\.tensorbin$", path).group(1))]
        return ttnn.from_torch(value, dtype=dtype, layout=layout, device=device, memory_config=memory_config if device else None)


def _on_the_computer(inputs, function, mesh_shape=None):
    """For the parts of a model that tt-mlir leaves to the processor of the computer."""
    import ttnn

    results = function(*(ttnn.to_torch(tensor) for tensor in inputs))
    if isinstance(results, (list, tuple)):
        return tuple(map(ttnn.from_torch, results))
    return ttnn.from_torch(results)


def compile(model, args, options=(), device=None, weight_argnums=()):
    """Compiles a model for the shapes and types of `args` and returns a function that takes arguments like them.

    options         more options for tt-mlir's ttir-to-emitpy-pipeline, such as {"experimental-weight-dtype": "bfp_bf8"}
    device          an open device of ttnn; without it the first card is opened
    weight_argnums  for a JAX function: the arguments that hold weights. They go to the card once, with their values in `args`
    """
    import torch

    if isinstance(model, torch.nn.Module):
        text, kinds, weights = frontends.from_torch(model, args)
        program, dtypes = Program(text, kinds, weights, options, device), _result_types(text)

        def run(*inputs):
            results = [r.to(t) for r, t in zip(program(*inputs), dtypes, strict=True)]
            return results[0] if len(results) == 1 else tuple(results)

    elif hasattr(model, "graph") and hasattr(model, "opset_import"):
        text, kinds, weights = frontends.from_onnx(model)
        program, dtypes = Program(text, kinds, weights, options, device), _result_types(text)

        def run(*inputs):
            return [r.to(t) for r, t in zip(program(*inputs), dtypes, strict=True)]

    else:
        import jax

        text, kinds, tree = frontends.from_jax(model, args, weight_argnums)
        weights = [_from_jax(leaf) for i in weight_argnums for leaf in jax.tree.leaves(args[i])]
        program, dtypes = Program(text, kinds, weights, options, device), _result_types(text)

        def run(*inputs):
            leaves = [_from_jax(leaf) for i, a in enumerate(inputs) if i not in weight_argnums for leaf in jax.tree.leaves(a)]
            results = [jax.dlpack.from_dlpack(r.to(t).contiguous()) for r, t in zip(program(*leaves), dtypes, strict=True)]
            return jax.tree.unflatten(tree, results)

    run.program = program
    return run


def torch_backend(graph_module, example_inputs, options=(), **_):
    """What torch.compile(model, backend="tt") calls. A graph is compiled at its first run."""
    program = types.SimpleNamespace(run=None)

    def run(*args):
        if program.run is None:
            text, kinds = frontends.from_torch_graph(graph_module, args)
            compiled = Program(text, kinds, [a.detach() for a, k in zip(args, kinds) if k != "input"], options)
            dtypes = _result_types(text)
            program.run = lambda *a: tuple(
                r.to(t) for r, t in zip(compiled(*(x for x, k in zip(a, kinds) if k == "input")), dtypes, strict=True)
            )
        return program.run(*args)

    return run


def _from_jax(array):
    import torch

    return torch.from_dlpack(array) if hasattr(array, "__dlpack__") else torch.as_tensor(array)


def _result_types(text):
    """The card has fewer types than the model. Its results go back to the type that the model gives."""
    import torch

    names = {"f64": torch.float64, "f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16, "i64": torch.int64, "i32": torch.int32,
             "ui32": torch.uint32, "i16": torch.int16, "ui16": torch.uint16, "i8": torch.int8, "ui8": torch.uint8, "i1": torch.bool}
    results = re.search(rf"func\.func [^\n]*@{frontends.ENTRY}\(.*?\) -> (.*?) (?:attributes )?\{{\n", text, re.S).group(1)
    return [names[t] for t in re.findall(r"tensor<(?:\d+x)*(\w+?)>", results)]
