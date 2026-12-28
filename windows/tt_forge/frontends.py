# SPDX-FileCopyrightText: (c) 2026 SoakLab
#
# SPDX-License-Identifier: Apache-2.0
"""Turns models of PyTorch, JAX and ONNX into StableHLO text, the common form that tt-mlir reads.

Each function returns the text and the kinds of the arguments of its function `forward`. Weights are arguments of the kind
"parameter" and not constants in the text: the text of a large model would take as many gigabytes as its weights, and more.
"""

import math
import re

ENTRY = "forward"


# Layers that tt-mlir has one operation for. torch-mlir leaves them whole, and _to_stablehlo writes them.
_WHOLE = ["aten.layer_norm", "aten.native_layer_norm", "aten.scaled_dot_product_attention"]
# torch-mlir writes the first two as StableHLO's remainder, which has the sign of fmod, and has nothing for the others.
_WHOLE += ["aten.remainder.Tensor", "aten.remainder.Scalar", "aten.fmod.Tensor", "aten.fmod.Scalar"]


def _to_stablehlo(module):
    """Lowers a module in the torch dialect and returns the text.

    torch-mlir takes GELU, LayerNorm and attention apart, into forms in which tt-mlir does not find them any more. On the
    card each of them is one operation, which is faster and more exact than its parts. So they are written here first, in
    the forms that tt-mlir knows.
    """
    from torch_mlir import ir, passmanager

    root = module.operation
    with root.context, ir.Location.unknown():
        lowering = passmanager.PassManager.parse("builtin.module(torch-backend-to-stablehlo-backend-pipeline)")
        # Loads the dialects. An operation made before its dialect is loaded turns into another one when that happens.
        tensor = "!torch.vtensor<[1],f32>"
        lowering.run(ir.Module.parse(f"func.func @f(%x: {tensor}) -> {tensor} {{ return %x : {tensor} }}").operation)
        # With more than one function in the module, StableHLO's passes ask for one named main.
        root.regions[0].blocks[0].operations[0].attributes["sym_name"] = ir.StringAttr.get("main")
        for name, write in _WRITERS.items():
            for number, operation in enumerate(_operations(root, name)):
                write(_Writer(operation, root, f"{name.rpartition('.')[2]}_{number}"))
        # Takes apart what the functions above have left.
        passmanager.PassManager.parse("builtin.module(func.func(torch-decompose-complex-ops))").run(root)
        lowering.run(root)
    return _inline_constants(str(module)).replace("@main(", f"@{ENTRY}(", 1)


def _inline_constants(text):
    """Writes the numbers of tensors made inside a model, such as torch.tensor([1, 5]), in their places.

    torch-mlir puts them at the end of the text as resources, and tt-mlir cannot read constants from there.
    """
    text, _, resources = text.partition("\n{-#")
    # A resource is a string of hexadecimal digits. The first four bytes are not numbers, they tell the alignment.
    data = {name: digits[8:] for name, digits in re.findall(r'^\s*("?[^\s"]+"?): "0x([0-9A-Fa-f]+)"', resources, re.M)}
    return re.sub(r'dense_resource<("?[^\s">]+"?)>', lambda found: f'dense<"0x{data[found[1]]}">', text)


class _Writer:
    """Writes StableHLO in the place of one operation of the torch dialect."""

    def __init__(self, operation, root, name):
        from torch_mlir import ir

        self.operands, self.type = list(operation.operands), self.tensor_type(operation.results[0])
        # Whether anything needs a result after the first one.
        self.more_used = any(len(list(result.uses)) for result in list(operation.results)[1:])
        self._operation, self._root, self._name = operation, root, name
        self._where = ir.InsertionPoint(operation)

    def tensor_type(self, value):
        """!torch.vtensor<[2,16],f32> is tensor<2x16xf32> outside of the torch dialect. None if a size is not known."""
        from torch_mlir import ir

        found = re.fullmatch(r"!torch\.vtensor<\[([\d,]*)\],(\w+)>", str(value.type))
        # The signed integers are called si64 there and i64 here.
        return found and self.type_of([size for size in found[1].split(",") if size], re.sub(r"^si", "i", found[2]))

    def python(self, value):
        """The value of a constant, of a list of constants, or None. Raises ValueError if it is not known now."""
        from torch_mlir import ir

        made_by = getattr(value.owner, "name", "")
        if made_by == "torch.constant.none":
            return None
        if made_by == "torch.prim.ListConstruct":
            return [self.python(item) for item in value.owner.operands]
        if made_by not in ("torch.constant.int", "torch.constant.float", "torch.constant.bool", "torch.constant.str"):
            raise ValueError(made_by)
        attribute = value.owner.attributes["value"]
        kinds = {"int": ir.IntegerAttr, "float": ir.FloatAttr, "bool": ir.BoolAttr, "str": ir.StringAttr}
        return kinds[made_by.rpartition(".")[2]](attribute).value

    def make(self, name, result, /, *operands, **attributes):
        from torch_mlir import ir

        return ir.Operation.create(name, results=[result], operands=operands, attributes=attributes, ip=self._where).results[0]

    def tensor(self, value):
        return self.make("torch_c.to_builtin_tensor", self.tensor_type(value), value)

    def constant(self, value, tensor_type):
        from torch_mlir import ir

        if isinstance(value, (int, float)):
            whole = isinstance(ir.RankedTensorType(tensor_type).element_type, ir.IntegerType)
            value = str(int(value)) if whole else f"{value:.17e}"
        return self.make("stablehlo.constant", tensor_type, value=ir.Attribute.parse(f"dense<{value}> : {tensor_type}"))

    def sizes(self, value):
        from torch_mlir import ir

        return list(ir.RankedTensorType(getattr(value, "type", value)).shape)

    def type_of(self, sizes, element):
        from torch_mlir import ir

        return ir.Type.parse("tensor<" + "".join(f"{size}x" for size in sizes) + f"{element}>")

    def reshape(self, value, sizes):
        from torch_mlir import ir

        kind = self.type_of(sizes, ir.RankedTensorType(value.type).element_type)
        return value if value.type == kind else self.make("stablehlo.reshape", kind, value)

    def four_dimensions(self, value, before, last=None):
        """Repeats `value` along dimensions of size 1 until its shape is [*before, *last], and makes it [batch, heads, *last]."""
        from torch_mlir import ir

        own = self.sizes(value)
        last = last or own[-2:]
        missing = len(before) + 2 - len(own)
        if [1] * missing + own != [*before, *last]:
            kind = self.type_of([*before, *last], ir.RankedTensorType(value.type).element_type)
            places = ir.DenseI64ArrayAttr.get(list(range(missing, len(before) + 2)))
            value = self.make("stablehlo.broadcast_in_dim", kind, value, broadcast_dimensions=places)
        return self.reshape(value, [math.prod(before[:-1]), before[-1] if before else 1, *last])

    def like_result(self, value):
        """A tensor or a number, with the shape and the kind of numbers of the result."""
        from torch_mlir import ir

        if self.tensor_type(value) is None:
            return self.constant(self.python(value), self.type)
        value = self.tensor(value)
        own, element = self.sizes(value), ir.RankedTensorType(self.type).element_type
        if ir.RankedTensorType(value.type).element_type != element:
            value = self.make("stablehlo.convert", self.type_of(own, element), value)
        if value.type == self.type:
            return value
        last = len(self.sizes(self.type))
        places = ir.DenseI64ArrayAttr.get(list(range(last - len(own), last)))
        return self.make("stablehlo.broadcast_in_dim", self.type, value, broadcast_dimensions=places)

    def compare(self, a, direction, b):
        from torch_mlir import ir

        how = ir.Attribute.parse(f"#stablehlo<comparison_direction {direction}>")
        return self.make("stablehlo.compare", self.type_of(self.sizes(a), "i1"), a, b, comparison_direction=how)

    def composite(self, name, attributes, *operands, result=None):
        """One operation of tt-mlir. StableHLO wants a function that takes it apart. It is never used, and if it ever is,
        the compiler stops at the call in it that nothing knows."""
        from torch_mlir import ir

        result = result or self.type
        types = ", ".join(str(operand.type) for operand in operands)
        arguments = ", ".join(f"%{i}: {operand.type}" for i, operand in enumerate(operands))
        names = ", ".join(f"%{i}" for i in range(len(operands)))
        self._root.regions[0].blocks[0].append(
            ir.Operation.parse(
                f"func.func private @{self._name}({arguments}) -> {result} {{\n"
                f'  %r = stablehlo.custom_call @"{name}"({names}) : ({types}) -> {result}\n'
                f"  return %r : {result}\n}}"
            )
        )
        return self.make(
            "stablehlo.composite",
            result,
            *operands,
            name=ir.StringAttr.get(name),
            composite_attributes=ir.Attribute.parse(attributes),
            decomposition=ir.FlatSymbolRefAttr.get(self._name),
        )

    def replace_with(self, value):
        result = self._operation.results[0]
        result.replace_all_uses_with(self.make("torch_c.from_builtin_tensor", result.type, value))
        self._operation.erase()


def _write_gelu(w):
    """x / 2 * (1 + erf(x / sqrt 2)), with erf as the call that tt-mlir knows. It makes one operation of that again."""
    from torch_mlir import ir

    if w.type is None or w.python(w.operands[1]) != "none":
        return
    x = w.tensor(w.operands[0])
    scaled = w.make("stablehlo.multiply", w.type, x, w.constant(0.7071067811865476, w.type))
    erf = w.make("stablehlo.custom_call", w.type, scaled, call_target_name=ir.StringAttr.get("mhlo.erf"))
    half = w.make("stablehlo.multiply", w.type, x, w.constant(0.5, w.type))
    w.replace_with(w.make("stablehlo.multiply", w.type, half, w.make("stablehlo.add", w.type, erf, w.constant(1.0, w.type))))


def _write_layer_norm(w):
    x, shape, weight, bias, epsilon = w.operands[:5]
    given = [v for v in (weight, bias) if getattr(v.owner, "name", "") != "torch.constant.none"]
    # On the card it works over the last dimension.
    # The form that ONNX models use also gives the mean and the deviation, which the card does not.
    if w.type is None or len(w.python(shape)) != 1 or given == [bias] or None in map(w.tensor_type, given) or w.more_used:
        return
    attributes = f"{{epsilon = {w.python(epsilon):.9e} : f32, normalized_shape = dense<{w.python(shape)}> : tensor<1xi64>}}"
    w.replace_with(w.composite("tenstorrent.layer_norm", attributes, *map(w.tensor, [x, *given])))


def _write_attention(w):
    from torch import broadcast_shapes
    from torch_mlir import ir

    *qkv, mask, dropout, causal, scale, groups = w.operands
    dropout, causal, scale, groups = map(w.python, (dropout, causal, scale, groups))
    if w.type is None or None in map(w.tensor_type, qkv):
        raise ValueError("scaled_dot_product_attention needs inputs whose shapes are known")
    if dropout:
        raise ValueError("scaled_dot_product_attention with dropout is for training. Use model.eval()")
    qkv = [w.tensor(v) for v in qkv]
    # PyTorch takes any number of dimensions before [length, width], the card takes [batch, heads, length, width].
    before = [w.sizes(v)[:-2] for v in qkv]
    if not groups:
        before = [list(broadcast_shapes(*before))] * 3
    query, key, value = operands = [w.four_dimensions(v, sizes) for v, sizes in zip(qkv, before)]
    if getattr(mask.owner, "name", "") != "torch.constant.none":
        if w.tensor_type(mask) is None:
            raise ValueError("scaled_dot_product_attention needs a mask whose shape is known")
        m = w.tensor(mask)
        if str(ir.RankedTensorType(m.type).element_type) == "i1":
            # True is "look at this one". The card adds the mask, so that is 0 and False is minus infinity.
            number = str(ir.RankedTensorType(w.type).element_type)
            kind = w.type_of(w.sizes(m), number)
            infinity = {"f32": "0xFF800000", "bf16": "0xFF80", "f16": "0xFC00"}[number]
            m = w.make("stablehlo.select", kind, m, w.constant(0.0, kind), w.constant(infinity, kind))
        sizes = w.sizes(m)[:-2]
        if all(size == 1 for size in sizes):
            sizes = [1, 1]
        elif len(before[0]) == 2:
            sizes = [1] * (2 - len(sizes)) + sizes
        else:
            sizes = before[0]
        operands.append(w.four_dimensions(m, sizes, [w.sizes(query)[2], w.sizes(key)[2]]))
    attributes = f"is_causal = {str(causal).lower()}" + (f", scale = {scale:.9e} : f32" if scale is not None else "")
    result = w.type_of(w.sizes(query)[:3] + w.sizes(value)[3:], str(ir.RankedTensorType(w.type).element_type))
    name = "tenstorrent.scaled_dot_product_attention"
    w.replace_with(w.reshape(w.composite(name, f"{{{attributes}}}", *operands, result=result), w.sizes(w.type)))


def _write_fmod(w):
    """What is left has the sign of the first number."""
    if w.type is None:
        raise ValueError("fmod needs inputs whose shapes are known")
    w.replace_with(w.make("stablehlo.remainder", w.type, *map(w.like_result, w.operands)))


def _write_remainder(w):
    """What is left has the sign of the second number."""
    if w.type is None:
        raise ValueError("remainder needs inputs whose shapes are known")
    x, y = map(w.like_result, w.operands)
    left, zero = w.make("stablehlo.remainder", w.type, x, y), w.constant(0, w.type)
    signs_differ = w.compare(w.compare(left, "LT", zero), "NE", w.compare(y, "LT", zero))
    wrong = w.make("stablehlo.and", signs_differ.type, w.compare(left, "NE", zero), signs_differ)
    w.replace_with(w.make("stablehlo.select", w.type, wrong, w.make("stablehlo.add", w.type, left, y), left))


_WRITERS = {
    "torch.aten.fmod.Scalar": _write_fmod,
    "torch.aten.fmod.Tensor": _write_fmod,
    "torch.aten.remainder.Scalar": _write_remainder,
    "torch.aten.remainder.Tensor": _write_remainder,
    "torch.aten.gelu": _write_gelu,
    "torch.aten.layer_norm": _write_layer_norm,
    "torch.aten.native_layer_norm": _write_layer_norm,
    "torch.aten.scaled_dot_product_attention": _write_attention,
}


def _operations(operation, name):
    found = []
    for region in operation.regions:
        for block in region:
            for op in block:
                found += [op.operation] if op.operation.name == name else _operations(op.operation, name)
    return found


def _argmin(input, dim=None, keepdim=False):
    # tt-mlir has only argmax. ~x is -x - 1, which exists for every integer.
    return (-input if input.is_floating_point() else ~input).argmax(dim, keepdim)


def _max_pool2d(input, kernel_size, stride=(), padding=(0, 0), dilation=(1, 1), ceil_mode=False):
    """With ceil_mode, torch-mlir pads the start as much as the end, which moves all windows. Here only the end is padded."""
    import torch

    if not ceil_mode:
        return NotImplemented  # Leaves the operation as it is.

    def pair(value):
        return list(value) * 2 if len(value) == 1 else list(value)

    kernel, stride, padding, dilation = pair(kernel_size), pair(stride or kernel_size), pair(padding), pair(dilation)
    more = []
    for size, k, s, p, d in zip(input.shape[-2:], kernel, stride, padding, dilation, strict=True):
        room = size + 2 * p - d * (k - 1) - 1
        steps = math.ceil(room / s)
        # PyTorch leaves out a window that would start in the padding at the end.
        steps -= steps * s >= size + p
        more.append(max(steps * s - room, 0))
    if any(more):
        lowest = -math.inf if input.is_floating_point() else torch.iinfo(input.dtype).min
        input = torch.nn.functional.pad(input, (0, more[1], 0, more[0]), value=lowest)
    return torch.ops.aten.max_pool2d.default(input, kernel, stride, padding, dilation, False)


def _remainder_of_number(input, other):
    import torch

    return torch.ops.aten.remainder.Tensor(torch.full((), input), other)


def _unfold(input, dimension, size, step):
    import torch

    dimension %= input.dim()
    starts = torch.arange(0, input.shape[dimension] - size + 1, step)
    chosen = input.index_select(dimension, (starts[:, None] + torch.arange(size)).flatten())
    return chosen.unflatten(dimension, (len(starts), size)).movedim(dimension + 1, -1)


def _cdist(x1, x2, p=2.0, compute_mode=None):
    import torch

    apart = (x1.unsqueeze(-2) - x2.unsqueeze(-3)).abs()
    if p == 0:
        return (apart != 0).to(apart.dtype).sum(-1)
    if p == math.inf:
        return apart.amax(-1)
    return apart.sum(-1) if p == 1 else (apart * apart).sum(-1).sqrt() if p == 2 else apart.pow(p).sum(-1).pow(1 / p)


def _compute_constants(program):
    """Computes on the PC what does not depend on the arguments, such as positions and masks.

    torch-mlir would do that too, but it keeps the result of every step: 40 GB for the masks of a small Swin.
    """
    import operator

    import torch

    module, graph, limit = program.graph_module, program.graph_module.graph, 1 << 22
    lifted, values = program.graph_signature.inputs_to_lifted_tensor_constants, {}

    def computable(node):
        target, result = node.target, node.meta.get("val")
        if isinstance(target, torch._ops.OpOverload):
            if target._schema.is_mutable or torch.Tag.nondeterministic_seeded in target.tags:
                return False
        elif target is not operator.getitem:
            return False
        small = not isinstance(result, torch.Tensor) or result.numel() <= limit
        return small and all(n in values for n in node.all_input_nodes)

    for node in graph.nodes:
        if node.op == "placeholder" and node.name in lifted:
            values[node] = program.constants[lifted[node.name]]
        elif node.op == "call_function" and computable(node):
            args, kwargs = torch.fx.node.map_arg((node.args, node.kwargs), values.__getitem__)
            values[node] = node.target(*args, **kwargs)

    for number, (node, value) in enumerate(values.items()):
        # What zeros or arange make by themselves can stay as it is, and so can a tensor of equal numbers.
        if not node.all_input_nodes or not isinstance(value, torch.Tensor) or all(user in values for user in node.users):
            continue
        if value.numel() == 0 or bool((value == value.flatten()[0]).all()):
            continue
        name = f"_computed_{number}"
        module.register_buffer(name, value.detach().clone(memory_format=torch.contiguous_format))
        with graph.inserting_before(node):
            constant = graph.get_attr(name)
        constant.meta = dict(node.meta)
        node.replace_all_uses_with(constant)
    graph.eliminate_dead_code()


def _import(module, args):
    """A PyTorch module as a module of the torch dialect."""
    import torch
    from torch_mlir import fx
    from torch_mlir.extras.fx_decomp_util import get_decomposition_table

    aten = torch.ops.aten
    # torch-mlir keeps interpolate(mode="nearest") whole, and its way to StableHLO has nothing for it.
    more = torch._decomp.get_decompositions([aten.upsample_nearest2d.vec, aten.im2col.default, aten.col2im.default])
    more[aten.argmin.default] = _argmin
    more[aten.max_pool2d.default] = _max_pool2d
    more[aten.remainder.Scalar_Tensor] = _remainder_of_number
    more[aten.cdist.default] = _cdist
    more[aten.unfold.default] = _unfold
    table = {**get_decomposition_table(_WHOLE), **more}
    program = torch.export.export(module, args, strict=False).run_decompositions(table)
    _compute_constants(program)
    return fx.export_and_import(program, output_type="torch", func_name=ENTRY, backend_legal_ops=_WHOLE, decomposition_table={})


def from_torch(module, args):
    """`module` is called with `args`. Returns (text, kinds, weights); the weights come before `args`."""
    import torch

    state = {**dict(module.named_parameters()), **dict(module.named_buffers())}

    class WeightsAsArguments(torch.nn.Module):
        def forward(self, weights, *args):
            return torch.func.functional_call(module, dict(zip(state, weights)), args)

    weights = [t.detach() for t in state.values()]
    text = _to_stablehlo(_import(WeightsAsArguments(), (weights, *args)))
    return text, ["parameter"] * len(weights) + ["input"] * len(args), weights


def from_torch_graph(graph_module, args):
    """For torch.compile, which has made the weights arguments already. Returns (text, kinds)."""
    from torch.nn import Parameter

    text = _to_stablehlo(_import(graph_module, args))
    names = [n.target for n in graph_module.graph.nodes if n.op == "placeholder"]
    kinds = ["parameter" if isinstance(a, Parameter) or "_buffers_" in n else "input" for n, a in zip(names, args, strict=True)]
    return text, kinds


def from_jax(function, args, weight_argnums=()):
    """The arguments in `weight_argnums` hold weights. Returns (text, kinds, tree of the results)."""
    import jax

    lowered = jax.jit(function, keep_unused=True).lower(*args)
    kinds = []
    for i, arg in enumerate(args):
        kinds += ["parameter" if i in weight_argnums else "input"] * len(jax.tree.leaves(arg))
    module = lowered.compiler_ir("stablehlo")
    if "chlo." in str(module):
        _without_chlo(module)
    return _without_fma(str(module)).replace("@main(", f"@{ENTRY}(", 1), kinds, lowered.out_tree


def _without_chlo(module):
    """JAX writes top_k, erf and others in the dialect CHLO. tt-mlir takes StableHLO only."""
    from jaxlib.mlir import passmanager
    from jaxlib.mlir.dialects import stablehlo

    stablehlo.register_stablehlo_passes()
    with module.context:
        passmanager.PassManager.parse("builtin.module(func.func(chlo-legalize-to-stablehlo))").run(module.operation)


def _without_fma(text):
    """The StableHLO of JAX has fma(a, b, c) = a * b + c. The older one of tt-mlir does not."""
    return re.sub(
        r"^(\s*)%(\w+) = stablehlo\.fma %(\w+), %(\w+), %(\w+) : (.+)$",
        r"\1%fma_\2 = stablehlo.multiply %\3, %\4 : \6\n\1%\2 = stablehlo.add %fma_\2, %\5 : \6",
        text,
        flags=re.M,
    )


def from_onnx(model):
    """`model` is an onnx.ModelProto. Returns (text, kinds, weights); the weights come after the inputs."""
    import onnx
    from onnx import numpy_helper
    from torch_mlir import ir, passmanager
    from torch_mlir.dialects import torch as torch_dialect
    from torch_mlir.extras import onnx_importer

    # The importer makes constants of the initializers. As inputs of the graph they become arguments.
    model = onnx.shape_inference.infer_shapes(model)
    stored = {t.name: t for t in model.graph.initializer}
    inputs = [i for i in model.graph.input if i.name not in stored]
    # Shapes, axes and the like have to stay constants, because the shape of the result depends on them.
    weights = {n: t for n, t in stored.items() if t.data_type in _FLOATS and len(t.dims) > 0}
    kept = [t for n, t in stored.items() if n not in weights]
    del model.graph.initializer[:], model.graph.input[:]
    model.graph.initializer.extend(kept)
    model.graph.input.extend(inputs + [onnx.helper.make_tensor_value_info(n, t.data_type, t.dims) for n, t in weights.items()])

    context = ir.Context()
    torch_dialect.register_dialect(context)
    info = onnx_importer.ModelInfo(model)
    module = info.create_module(context=context).operation
    onnx_importer.NodeImporter.define_function(info.main_graph, module).import_all()
    whole = "{backend-legal-ops=" + ",".join(_WHOLE) + "}"
    passmanager.PassManager.parse(f"builtin.module(torch-onnx-to-torch-backend-pipeline{whole})", context=context).run(module)
    text = _to_stablehlo(module)
    return text, ["input"] * len(inputs) + ["parameter"] * len(weights), [numpy_helper.to_array(t) for t in weights.values()]


_FLOATS = {1, 10, 11, 16}  # FLOAT, FLOAT16, DOUBLE, BFLOAT16 of onnx.TensorProto.DataType
