# TT-Forge on Windows

TT-Forge runs models written in PyTorch, JAX or ONNX on Tenstorrent cards without rewriting them. This folder is a front end for
**Windows 11 with the [tt-wind](https://github.com/SoakLab/tt-wind) driver**.
A community project, not made or supported by Tenstorrent. [한국어](README.ko.md)

- [How it differs from Linux](#how-it-differs-from-linux)
- [Versions that belong together](#versions-that-belong-together)
- [Install](#install)
- [Use](#use)
- [Build](#build)
- [What has been tested](#what-has-been-tested)
- [What does not work](#what-does-not-work)
- [Licences](#licences)

## How it differs from Linux

On Linux, models of PyTorch and JAX go through TT-XLA, and those of ONNX through TT-Forge-ONNX. Both need programs that exist for
Linux only (`torch-xla`, a runtime built with Clang). On Windows all three take one way:

| Step | Done by |
|---|---|
| 1. Model to StableHLO, a common text form for models | `torch-mlir` for PyTorch and ONNX, JAX itself |
| 2. StableHLO to Python code that calls TT-NN | `ttmlir-opt.exe` and `ttmlir-translate.exe` of [tt-mlir](https://github.com/SoakLab/tt-mlir/tree/windows), the same compiler as on Linux |
| 3. Running that code | [ttnn](https://github.com/SoakLab/tt-metal/tree/p150-windows/windows) for Windows |

You can read the code of step 2: it is in `program.source`.

## Versions that belong together

[Which parts you need](https://github.com/SoakLab/tt-wind/blob/p100-p150/docs/which.md) shows how all the Windows ports fit together.

| Part | Version | Needs |
|---|---|---|
| Card | Blackhole p150a, firmware 19.18 | |
| [tt-wind](https://github.com/SoakLab/tt-wind), the driver | 100.4.8.0 | Windows 11 |
| [ttnn and ttnn-sfpi](https://github.com/SoakLab/tt-metal/releases) | 0.81.0.dev20261017+windows2, 7.88.0+windows1 | tt-wind |
| **tt-forge-windows** (holds the two programs of tt-mlir 0.0.4231) | **0.1.0+windows1** | ttnn, PyTorch, torch-mlir 20261101 |
| Python | 3.13, 64 bit | |

## Install

1. Install the driver with the setup program of [tt-wind](https://github.com/SoakLab/tt-wind). `ttwind-info status` must show the card.
2. Get the wheels of `ttnn` and `ttnn-sfpi` from the [releases of the tt-metal port](https://github.com/SoakLab/tt-metal/releases)
   and the wheel of `tt-forge-windows` from the [releases here](../../../releases).
3. In the folder with the wheels:

   ```bat
   py -3.13 -m venv venv
   venv\Scripts\activate
   pip install --find-links . "ttnn==0.81.0.dev20261017+windows2" "tt-forge-windows[jax,onnx]==0.1.0+windows1"
   pip check
   ```

   Without JAX or ONNX, leave out their names in the brackets. Do not run `pip install tt-forge`: that is the package for Linux.

## Use

PyTorch, as with TT-Forge on Linux:

```python
import torch

model = torch.nn.Sequential(torch.nn.Linear(64, 256), torch.nn.GELU(), torch.nn.Linear(256, 64)).eval()
with torch.no_grad():
    print(torch.compile(model, backend="tt")(torch.randn(32, 64)))
```

PyTorch, JAX or ONNX with one function. It takes the model and example inputs, whose shapes and types are then fixed:

```python
import tt_forge

run = tt_forge.compile(model, (torch.randn(32, 64),))         # torch.nn.Module
run = tt_forge.compile(function, (weights, x), weight_argnums=(0,))  # JAX: argument 0 stays on the card
run = tt_forge.compile(onnx.load("model.onnx"), ())           # ONNX
result = run(x)
print(run.program.source)                                     # the generated Python code
```

The weights go to the card once, at the first call. The very first time, that call also compiles the kernels: 25 to 35 s for a transformer with
12 layers, up to three minutes for a large image model. They stay on the disk, and later programs start in 3 to 5 s.

Options of tt-mlir's pipeline go into `options`. For example, weights in the 8 bit block format, which need half the memory:

```python
run = tt_forge.compile(model, (x,), options={"experimental-weight-dtype": "bfp_bf8"})
```

The math fidelity is how many passes the multiplier makes over the bits of its inputs: `lofi`, `hifi2`, `hifi3` or `hifi4`. tt-mlir
takes `hifi4` with FP32 accumulation, the most precise. With 8 bit weights `hifi2` already uses all their bits and takes half the passes:

```python
run = tt_forge.compile(model, (x,), options={"experimental-weight-dtype": "bfp_bf8", "compute-cfg-math-fidelity": "hifi2"})
```

Two settings differ from those of TT-Forge on Linux, for the sake of accuracy: `compute-cfg-packer-l1-acc` is on, because the partial sums
of large convolutions otherwise lose bits, and `compute-cfg-math-approx-mode` is off, because the fast exponential inside softmax is up to 4 %
off. The multiplier of the card takes 10 bits after the leading one of each FP32 number, so products are right to about three digits.

GELU, LayerNorm (over the last dimension) and `scaled_dot_product_attention` reach tt-mlir whole. It then writes attention as matrix products and a
softmax, because TT-NN's own operation for it takes only 16 bit and 8 bit numbers. For long inputs that needs much memory: one score for
each pair of positions and each head. A model in BFLOAT16 whose heads have a width that is a multiple of 32 can keep the one operation:

```python
model = model.to(torch.bfloat16)
run = tt_forge.compile(model, (x.to(torch.bfloat16),), options={"enable-ttnn-decomposition-pass": "false"})
```

## Build

First build `ttmlir-opt` and `ttmlir-translate` as the [guide of the tt-mlir port](https://github.com/SoakLab/tt-mlir/tree/windows/windows)
says. Then:

```bat
git clone -b windows https://github.com/SoakLab/tt-forge.git C:\tf\src
py -3.13 C:\tf\src\windows\make_wheel.py <tt-mlir folder> <its build folder> <its toolchain folder> C:\tf\wheels
```

## What has been tested

On one PC with one p150a (firmware 19.18, 120 cores, of which ttnn uses 110, tt-wind 100.4.8.0, Windows 11):

- **Two models with their published weights.** The answers of the card and of the PC (PyTorch in FP32) have a correlation of 0.99989 for
  DINOv2-small, which turns pictures into features, and 0.99995 for multilingual-e5-base, which does so for text. In three runs
  one call took 23 to 28 ms and 23 to 33 ms, on the CPU of the same PC (6 cores) 45 to 66 ms and 102 to 108 ms.
- **Single functions**: 158 programs of PyTorch, all right. Of 55 programs of JAX 52 are right, and three stop with an error: `erfinv`,
  `lgamma` and `scan`.
- **16 image models of torchvision** in their full size, among them ResNet, MobileNet, EfficientNet, ConvNeXt, ViT, Swin, DenseNet, MaxViT and
  DeepLabV3, with random weights. The correlation is above 0.9999 for ConvNeXt, ViT, Swin and SqueezeNet, 0.96 to 0.9999 for ten others, and
  0.82 to 0.83 for DeepLabV3 and FCN. A PC that cuts the inputs of its products to the 10 bits of the card gets 0.90 to 0.91 for
  those two.
- **19 models of Hugging Face Transformers** in small sizes with random weights, among them BERT, GPT-2, Llama, Mistral, Qwen, Gemma, Phi, T5, CLIP, Whisper
  and SegFormer: 18 are right, with a correlation above 0.99999. wav2vec2 stops with an error.

To try it yourself, in the folder `windows/tests` of this repository:

```bat
pip install pytest
pytest test_convert.py    :: converts models, needs no card
pytest test_card.py       :: compares the answers of the card with those of the PC
```

Not tested: p100, p300, the 800 models of tt-forge-models.

## What does not work

- **Several cards**, and `torch_xla` programs: the programs of upstream's `demos` folder have to be changed to the calls above.
- **Training** through the compiler. TT-Train and hand-written TT-NN code can train.
- Inputs whose shape changes from call to call: compile once for each shape.
- Loops in the model (`lax.scan`, `lax.while_loop`) and `lax.dynamic_update_slice` at a place that is only known at run time.
- Functions of JAX that look at the bits of a number, such as `erfinv` and `nextafter`, or that JAX leaves to the PC, such as `gammaln`.
- Random numbers made inside a JAX model: they need a loop.
- One-dimensional convolutions with very wide filters, such as the 128 wide one of wav2vec2: they need more memory than a core has. TT-NN
  stops with an error.
- Whole numbers outside the range of `int8` or `int16` do not wrap around when they are converted to these types.

## Questions and problems

Please [open an issue](https://github.com/SoakLab/tt-forge/issues) in this repository, in English or Korean. Tenstorrent does not support this port. It helps to give
the command, the whole error text and the versions of Windows, of the driver and of the packages.

## Licences

This folder is under the Apache License 2.0. The wheel holds programs with code of tt-mlir, StableHLO, Shardy and FlatBuffers
(Apache License 2.0) and LLVM (Apache License 2.0 with LLVM exceptions). Their texts are in the wheel.
