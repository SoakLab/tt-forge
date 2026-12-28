# SPDX-FileCopyrightText: (c) 2026 SoakLab
# SPDX-License-Identifier: Apache-2.0
"""Models become TT-NN code in which GELU, LayerNorm and attention are still whole. Needs no card."""
import re

import pytest
import torch
import torch.nn.functional as F
from tt_forge import compiler, frontends

BF16 = torch.bfloat16
X = torch.randn(2, 4, 16, 32)


class Model(torch.nn.Module):
    def __init__(self, function, **layers):
        super().__init__()
        self.function = function
        for name, layer in layers.items():
            setattr(self, name, layer)

    def forward(self, *args):
        return self.function(self, *args)


def count(code, name):
    return len(re.findall(rf"= ttnn\.{name}\(", code))


def convert(model, *args):
    with torch.no_grad():
        text, kinds, _ = frontends.from_torch(model.eval(), args)
    return compiler.to_python(text, kinds)


@pytest.mark.parametrize(
    "layer, whole",
    [
        (torch.nn.LayerNorm(32), 1),
        (torch.nn.LayerNorm(32, bias=False), 1),
        (torch.nn.LayerNorm(32, elementwise_affine=False), 1),
        # The card works over the last dimension only, so this one is taken apart.
        (torch.nn.LayerNorm((16, 32)), 0),
    ],
)
@pytest.mark.parametrize("number", [torch.float32, BF16])
def test_layer_norm(layer, whole, number):
    code = convert(Model(lambda self, x: self.norm(x), norm=layer).to(number), X.to(number))
    assert count(code, "layer_norm") == whole


def test_native_layer_norm():
    def first(self, x):
        return torch.native_layer_norm(x, [32], None, None, 1e-5)[0]

    def first_and_mean(self, x):
        result = torch.native_layer_norm(x, [32], None, None, 1e-5)
        return result[0] + result[1]

    assert count(convert(Model(first), X), "layer_norm") == 1
    assert count(convert(Model(first_and_mean), X), "layer_norm") == 0


@pytest.mark.parametrize("number", [torch.float32, BF16])
def test_gelu(number):
    assert count(convert(Model(lambda self, x: F.gelu(x)), X.to(number)), "gelu") == 1
    convert(Model(lambda self, x: F.gelu(x, approximate="tanh")), X.to(number))


@pytest.mark.parametrize(
    "query, other, options",
    [
        (X, X, {}),
        (X, X, {"is_causal": True}),
        (X, X, {"scale": 0.5}),
        (X[0], X[0], {}),
        (X[0, 0], X[0, 0], {}),
        (X[0, 0], X[0, 0], {"attn_mask": torch.zeros(16, 16)}),
        (X, X, {"attn_mask": torch.zeros(1, 1, 16, 16)}),
        (X, X, {"attn_mask": torch.ones(2, 1, 1, 16, dtype=torch.bool)}),
        (torch.randn(2, 3, 4, 16, 32), torch.randn(2, 3, 4, 16, 32), {"attn_mask": torch.ones(3, 1, 16, 16, dtype=torch.bool)}),
        (X, torch.randn(1, 4, 9, 32), {}),
        (X, torch.randn(2, 2, 9, 32), {"enable_gqa": True}),
    ],
)
def test_attention(query, other, options):
    mask = options.get("attn_mask")
    rest = {name: value for name, value in options.items() if name != "attn_mask"}

    def attend(self, query, other, mask=None):
        return F.scaled_dot_product_attention(query, other, other, attn_mask=mask, **rest)

    code = convert(Model(attend), query, other, *([] if mask is None else [mask]))
    assert count(code, "softmax") == 1


def test_attention_stays_one_operation():
    model = Model(lambda self, x: F.scaled_dot_product_attention(x, x, x))
    text, kinds, _ = frontends.from_torch(model, (X.to(BF16),))
    code = compiler.to_python(text, kinds, {"enable-ttnn-decomposition-pass": "false"})
    assert "scaled_dot_product_attention(" in code and count(code, "softmax") == 0


def test_without_weights():
    code = convert(Model(lambda self, x: x * 2 + 1), X)
    assert count(code, "multiply") == 1 and count(code, "add") == 1


def test_rows_of_a_constant_table():
    """BERT adds its table of positions like this. The rows are known before the model runs."""
    table = torch.nn.Embedding(512, 32)
    code = convert(Model(lambda self, x: x + self.table(torch.arange(16)[None]), table=table), X[0])
    assert count(code, "add") == 1


def test_jax_multiply_and_add():
    """JAX has an operation that rounds once for both. The card has none."""
    jax = pytest.importorskip("jax")
    x = jax.numpy.ones((3, 40))
    code = compiler.to_python(*frontends.from_jax(jax.scipy.special.erfc, (x,))[:2])
    assert count(code, "multiply") > 1 and count(code, "add") > 1


def test_onnx():
    onnx = pytest.importorskip("onnx")
    from onnx import helper, numpy_helper

    shape = [2, 16, 32]
    nodes = [
        helper.make_node("LayerNormalization", ["x", "scale", "bias"], ["a"], axis=-1),
        helper.make_node("Gelu", ["a"], ["y"]),
    ]
    values = [
        numpy_helper.from_array(torch.ones(32).numpy(), "scale"),
        numpy_helper.from_array(torch.zeros(32).numpy(), "bias"),
    ]
    ends = [[helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)] for name in "xy"]
    model = helper.make_model(
        helper.make_graph(nodes, "graph", *ends, values), opset_imports=[helper.make_opsetid("", 20)]
    )
    code = compiler.to_python(*frontends.from_onnx(model)[:2])
    assert count(code, "layer_norm") == 1 and count(code, "gelu") == 1
