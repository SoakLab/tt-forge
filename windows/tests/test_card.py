# SPDX-FileCopyrightText: (c) 2026 Luxlith
# SPDX-License-Identifier: Apache-2.0
"""The card gives the same answers as the PC, for small models of PyTorch, JAX and ONNX. Needs a card."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F
import tt_forge

BF16 = torch.bfloat16


def numbers(x):
    return x.double() if isinstance(x, torch.Tensor) else torch.from_numpy(np.array(x, dtype=np.float64))


def same(want, run, least=0.99):
    """`run` is called twice: the second time takes the program that the first one has stored."""
    first, second = run(), run()
    assert len(want) == len(first) == len(second)
    for expected, got, again in zip(want, first, second):
        assert tuple(got.shape) == tuple(expected.shape) and str(got.dtype) == str(expected.dtype)
        expected, got, again = map(numbers, (expected, got, again))
        assert torch.equal(got, again)
        correlation = torch.corrcoef(torch.stack([expected.flatten(), got.flatten()]))[0, 1]
        assert correlation > least, f"correlation with the answer of the PC: {correlation:.6f}"


class Block(torch.nn.Module):
    """A block of a transformer."""

    def __init__(self, width=64, heads=4):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = torch.nn.LayerNorm(width), torch.nn.LayerNorm(width)
        self.qkv, self.out = torch.nn.Linear(width, 3 * width), torch.nn.Linear(width, width)
        self.up, self.down = torch.nn.Linear(width, 4 * width), torch.nn.Linear(4 * width, width)

    def forward(self, x, mask=None):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(batch, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.out(attended.transpose(1, 2).reshape(batch, length, width))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class TwoResults(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding, self.linear = torch.nn.Embedding(50, 32), torch.nn.Linear(32, 7)

    def forward(self, ids, mask):
        x = self.linear(self.embedding(ids) * mask[..., None])
        return x.softmax(-1), x.argmax(-1)


@pytest.fixture(autouse=True)
def fixed_numbers():
    torch.manual_seed(0)
    with torch.no_grad():
        yield


def test_torch_compile():
    model, x = Block().eval(), torch.randn(2, 16, 64)
    compiled = torch.compile(model, backend="tt")
    same([model(x)], lambda: [compiled(x)])


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"experimental-weight-dtype": "bfp_bf8"},
        {"experimental-weight-dtype": "bfp_bf8", "compute-cfg-math-fidelity": "hifi2"},
    ],
)
def test_block(options):
    model, x = Block().eval(), torch.randn(2, 16, 64)
    run = tt_forge.compile(model, (x,), options=options)
    same([model(x)], lambda: [run(x)])


def test_mask():
    model, x = Block().eval(), torch.randn(2, 40, 64)
    mask = torch.ones(40, 40, dtype=torch.bool).tril(3)
    run = tt_forge.compile(model, (x, mask))
    same([model(x, mask)], lambda: [run(x, mask)])


@pytest.mark.parametrize("options", [{}, {"enable-ttnn-decomposition-pass": "false"}])
def test_bfloat16(options):
    model, x = Block(128).eval(), torch.randn(2, 40, 128)
    want = model(x).to(BF16)
    run = tt_forge.compile(model.to(BF16), (x.to(BF16),), options=options)
    same([want], lambda: [run(x.to(BF16))])


def test_convolution():
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 8, 3, padding=1),
        torch.nn.BatchNorm2d(8),
        torch.nn.ReLU(),
        torch.nn.MaxPool2d(2),
        torch.nn.Flatten(),
        torch.nn.Linear(8 * 8 * 8, 10),
    ).eval()
    x = torch.randn(2, 3, 16, 16)
    run = tt_forge.compile(model, (x,))
    same([model(x)], lambda: [run(x)])


def close(function, *args, most=0.01):
    """The largest difference to the PC, as a share of the largest number, is at most `most`. 0 means equal."""

    class Model(torch.nn.Module):
        def forward(self, *args):
            return function(*args)

    want, got = function(*args), tt_forge.compile(Model(), args)(*args)
    assert got.shape == want.shape and got.dtype == want.dtype
    want, got = want.double(), got.double()
    assert (want - got).abs().max() <= most * want.abs().max()


NEAR = 1 + torch.rand(2, 4, 100) * 1e-4  # equal to each other in 16 bits
WHOLE = torch.randint(-(2**31), 2**31 - 1, (2, 4, 100), dtype=torch.int32)
SMALL = torch.arange(-90, 60, 3).view(2, 25)
IMAGE, NEGATIVE = torch.randn(1, 4, 17, 18), -1 - torch.rand(1, 4, 17, 18)


@pytest.mark.parametrize(
    "name, case",
    {
        # Numbers keep their 32 bits.
        "sort": (lambda x: x.sort(-1).values, (NEAR,), 0),
        "gather": (lambda x: x.gather(-1, x.argsort(-1)), (NEAR,), 0),
        "topk": (lambda x: x.topk(5).values, (NEAR,), 0),
        "argmax": (lambda x: x.argmax(-1), (NEAR,), 0),
        "rows": (lambda x, i: x[:, i], (NEAR, torch.tensor([3, 0, 2])), 0),
        "rows of integers": (lambda x, i: x[:, i], (WHOLE, torch.tensor([3, 0, 2])), 0),
        # Conversions between kinds of numbers.
        "to bool": (lambda x: x.bool(), (torch.tensor([[0.0, 0.4, -0.3, 1e-6, 2.0, -0.0]]),), 0),
        "to integer and back": (lambda x: x.int().float(), (torch.randn(2, 32) * 50,), 0),
        "to int8": (lambda x: x.to(torch.int8).int(), (SMALL,), 0),
        "to int16": (lambda x: (x * 300).to(torch.int16).int(), (SMALL,), 0),
        # The sign of the remainder.
        "fmod": (lambda x: torch.fmod(x, 3), (torch.randn(2, 32) * 20,), 1e-5),
        "remainder": (lambda x: torch.remainder(x, 3), (torch.randn(2, 32) * 20,), 1e-5),
        "remainder of a row": (lambda x, y: x % y, (torch.randn(2, 32) * 20, torch.randn(32) + 5), 1e-5),
        "remainder, multiples": (lambda x: x % -7, (SMALL.float() * 7,), 0),
        "remainder of a number": (lambda x: 50 % x, (torch.rand(2, 32) + 7,), 1e-5),
        "fmod of integers": (lambda x: torch.fmod(x, 7), (SMALL,), 0),
        "remainder of integers": (lambda x: x % 7, (SMALL,), 0),
        # Pooling.
        "max pool, padded": (lambda x: F.max_pool2d(x, 3, 2, 1, ceil_mode=True), (NEGATIVE,), 0.01),
        "average pool, padded": (lambda x: F.avg_pool2d(x, 3, 2, 1), (IMAGE,), 0.01),
        "average pool without the padding": (lambda x: F.avg_pool2d(x, 3, 2, 1, count_include_pad=False), (IMAGE,), 0.01),
        # Resizing.
        "nearest": (lambda x: F.interpolate(x, scale_factor=2), (IMAGE,), 0.01),
        "bilinear": (lambda x: F.interpolate(x, (31, 40), mode="bilinear"), (IMAGE,), 0.01),
        # Convolutions.
        "transposed": (lambda x, w: F.conv_transpose2d(x, w, stride=2, padding=1), (IMAGE, torch.randn(4, 8, 3, 3)), 0.01),
        "transposed, one dimension": (lambda x, w: F.conv_transpose1d(x, w, stride=2), (IMAGE[0], torch.randn(17, 8, 4)), 0.01),
        "far apart": (lambda x, w: F.conv2d(x, w, padding=36, dilation=36), (torch.randn(1, 320, 14, 14), torch.randn(256, 320, 3, 3)), 0.01),
        "unfold": (lambda x: F.unfold(x, 3, padding=1), (IMAGE,), 0),
        "fold": (lambda x: F.fold(x, (17, 18), 3, padding=1), (torch.randn(1, 36, 17 * 18),), 0.01),
        # Accuracy.
        "softmax": (lambda x: x.softmax(-1), (torch.randn(3, 40),), 0.005),
        "cdist": (lambda x, y: torch.cdist(x, y), (torch.randn(2, 9, 16), torch.randn(2, 5, 16)), 0.005),
        "constant in the code": (lambda x: x[..., :2] * torch.tensor([1.5, -2.5]), (NEAR,), 1e-5),
    }.items(),
)
def test_function(name, case):
    function, args, most = case
    close(function, *args, most=most)


def test_two_results():
    model, ids, mask = TwoResults().eval(), torch.randint(0, 50, (2, 12)), torch.ones(2, 12)
    run = tt_forge.compile(model, (ids, mask))
    same(list(model(ids, mask)), lambda: list(run(ids, mask)))


def test_jax():
    jax = pytest.importorskip("jax")
    key = jax.random.PRNGKey(0)
    weights = {"w": jax.random.normal(key, (64, 10)), "b": jax.numpy.ones(10)}
    x = jax.random.normal(key, (4, 64))

    def model(weights, x):
        x = x @ weights["w"] + weights["b"]
        return jax.numpy.tanh(x), jax.nn.softmax(x)

    run = tt_forge.compile(model, (weights, x), weight_argnums=(0,))
    same(model(weights, x), lambda: run(weights, x))


def test_jax_functions():
    jax = pytest.importorskip("jax")
    jnp, lax = jax.numpy, jax.lax
    x = jax.random.normal(jax.random.PRNGKey(0), (3, 40))
    image = jax.random.normal(jax.random.PRNGKey(1), (1, 9, 8, 4))
    kernel = jax.random.normal(jax.random.PRNGKey(2), (3, 3, 6, 4))
    around = ("NHWC", "HWIO", "NHWC")

    def average(x):
        return lax.reduce_window(x, 0.0, lax.add, (1, 3, 3, 1), (1, 2, 2, 1), "SAME") / 9

    for name, function, arg, most in [
        ("top_k", lambda x: lax.top_k(x, 5)[1], x, 0),
        ("argmin", lambda x: jnp.argmin(x, -1), x, 0),
        ("erf", jax.scipy.special.erf, x, 1e-3),
        ("erfc", jax.scipy.special.erfc, x, 1e-3),
        ("gelu", lambda x: jax.nn.gelu(x, approximate=False), x, 1e-3),
        ("fmod", lambda x: jnp.fmod(x * 5, 3), x, 1e-5),
        ("update", lambda x: lax.dynamic_update_slice(x, jnp.ones((1, 4)), (1, 3)), x, 0),
        ("average pool", average, image, 0.01),
        ("transposed", lambda x: lax.conv_transpose(x, kernel, (2, 2), "SAME", dimension_numbers=around, transpose_kernel=True), image, 0.01),
        ("gradient", jax.grad(lambda x: jnp.sum(jnp.tanh(lax.conv(x, jnp.ones((2, 9, 3, 3)), (1, 1), "SAME")) ** 2)), image, 0.01),
    ]:
        want, got = np.asarray(function(arg), np.float64), np.asarray(tt_forge.compile(function, (arg,))(arg), np.float64)
        assert want.shape == got.shape and abs(want - got).max() <= most * abs(want).max(), name


def test_onnx():
    onnx = pytest.importorskip("onnx")
    from onnx import helper, numpy_helper
    from onnx.reference import ReferenceEvaluator

    kernel, matrix = torch.randn(4, 3, 3, 3) / 3, torch.randn(256, 10) / 16
    nodes = [
        helper.make_node("Conv", ["x", "kernel"], ["a"], pads=[1] * 4),
        helper.make_node("Relu", ["a"], ["b"]),
        helper.make_node("Flatten", ["b"], ["c"]),
        helper.make_node("MatMul", ["c", "matrix"], ["d"]),
        helper.make_node("LayerNormalization", ["d", "ones"], ["y"], axis=-1),
    ]
    values = {"kernel": kernel, "matrix": matrix, "ones": torch.ones(10)}
    graph = helper.make_graph(
        nodes,
        "graph",
        [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 10])],
        [numpy_helper.from_array(value.numpy(), name) for name, value in values.items()],
    )
    model, x = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), torch.randn(1, 3, 8, 8)
    want = [torch.from_numpy(np.array(y)) for y in ReferenceEvaluator(model).run(None, {"x": x.numpy()})]
    run = tt_forge.compile(model, ())
    same(want, lambda: run(x))
