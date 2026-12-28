# 윈도우용 TT-Forge

TT-Forge는 PyTorch, JAX, ONNX로 만든 모델을 고쳐 쓰지 않고 Tenstorrent 카드에서 돌려 줍니다. 이 폴더는 **윈도우 11과
[tt-wind](https://github.com/SoakLab/tt-wind) 드라이버**에서 그렇게 하는 프로그램입니다.
개인이 만든 것이고 Tenstorrent가 만들거나 지원하지 않습니다. [English](README.md)

- [리눅스와 다른 점](#리눅스와-다른-점)
- [서로 맞는 버전](#서로-맞는-버전)
- [설치](#설치)
- [쓰는 법](#쓰는-법)
- [직접 빌드하기](#직접-빌드하기)
- [확인한 것](#확인한-것)
- [안 되는 것](#안-되는-것)
- [라이선스](#라이선스)

## 리눅스와 다른 점

리눅스에서는 PyTorch와 JAX 모델이 TT-XLA를, ONNX 모델이 TT-Forge-ONNX를 거칩니다. 둘 다 리눅스에만 있는 프로그램(`torch-xla` 등)이
필요합니다. 윈도우에서는 셋이 같은 길로 갑니다.

| 단계 | 맡는 프로그램 |
|---|---|
| 1. 모델을 StableHLO(모델을 적는 공통 글 형식)로 바꾸기 | PyTorch와 ONNX는 `torch-mlir`, JAX는 스스로 |
| 2. StableHLO를 TT-NN을 부르는 파이썬 코드로 바꾸기 | [tt-mlir](https://github.com/SoakLab/tt-mlir/tree/windows)의 `ttmlir-opt.exe`와 `ttmlir-translate.exe`. 리눅스와 같은 컴파일러 |
| 3. 그 코드 돌리기 | 윈도우용 [ttnn](https://github.com/SoakLab/tt-metal/tree/p150-windows/windows) |

2단계에서 나온 코드는 `program.source`에서 읽어 볼 수 있습니다.

## 서로 맞는 버전

윈도우용 포트들이 서로 어떻게 이어지는지는 [무엇이 필요한가요](https://github.com/SoakLab/tt-wind/blob/p100-p150/docs/which.ko.md)에 있습니다.

| 부분 | 버전 | 필요한 것 |
|---|---|---|
| 카드 | Blackhole p150a, 펌웨어 19.18 | |
| 드라이버 [tt-wind](https://github.com/SoakLab/tt-wind) | 100.4.8.0 | 윈도우 11 |
| [ttnn과 ttnn-sfpi](https://github.com/SoakLab/tt-metal/releases) | 0.81.0.dev20261017+windows2, 7.88.0+windows1 | tt-wind |
| **tt-forge-windows** (tt-mlir 0.0.4231의 두 프로그램이 들어 있음) | **0.1.0+windows1** | ttnn, PyTorch, torch-mlir 20261101 |
| 파이썬 | 3.13, 64비트 | |

## 설치

1. [tt-wind](https://github.com/SoakLab/tt-wind)의 설치 프로그램으로 드라이버를 깝니다. `ttwind-info status`에 카드가 보여야 합니다.
2. `ttnn`과 `ttnn-sfpi`의 설치 파일(wheel)은 [tt-metal 이식판의 배포 페이지](https://github.com/SoakLab/tt-metal/releases)에서,
   `tt-forge-windows`의 설치 파일은 [이 저장소의 배포 페이지](../../../releases)에서 받습니다.
3. 설치 파일을 둔 폴더에서:

   ```bat
   py -3.13 -m venv venv
   venv\Scripts\activate
   pip install --find-links . "ttnn==0.81.0.dev20261017+windows2" "tt-forge-windows[jax,onnx]==0.1.0+windows1"
   pip check
   ```

   JAX나 ONNX를 안 쓰면 대괄호 안에서 그 이름을 뺍니다. `pip install tt-forge`는 하지 마세요. 그것은 리눅스용입니다.

## 쓰는 법

PyTorch는 리눅스의 TT-Forge와 같습니다.

```python
import torch

model = torch.nn.Sequential(torch.nn.Linear(64, 256), torch.nn.GELU(), torch.nn.Linear(256, 64)).eval()
with torch.no_grad():
    print(torch.compile(model, backend="tt")(torch.randn(32, 64)))
```

함수 하나로 PyTorch, JAX, ONNX를 모두 돌릴 수도 있습니다. 모델과 예로 쓸 입력을 주면, 그 입력의 모양과 형식으로 고정됩니다.

```python
import tt_forge

run = tt_forge.compile(model, (torch.randn(32, 64),))         # torch.nn.Module
run = tt_forge.compile(function, (weights, x), weight_argnums=(0,))  # JAX: 0번 인자는 카드에 둡니다
run = tt_forge.compile(onnx.load("model.onnx"), ())           # ONNX
result = run(x)
print(run.program.source)                                     # 만들어진 파이썬 코드
```

가중치는 처음 부를 때 한 번만 카드로 갑니다. 맨 처음에는 커널(카드의 코어에서 도는 작은 프로그램)도 컴파일하므로,
층이 12개인 트랜스포머는 25~35초, 큰 영상 모델은 3분까지 걸립니다. 만든 커널은 디스크에 남아서, 다음부터는 3~5초면 시작합니다.

tt-mlir의 설정은 `options`로 줍니다. 예를 들어 가중치를 8비트 묶음 형식으로 두면 메모리가 절반만 듭니다.

```python
run = tt_forge.compile(model, (x,), options={"experimental-weight-dtype": "bfp_bf8"})
```

곱셈 정밀도(math fidelity)는 곱셈기가 입력의 비트를 몇 번에 나눠 곱하느냐입니다. `lofi`, `hifi2`, `hifi3`, `hifi4`가 있습니다. 기본은 가장
정밀한 `hifi4`이고, 더해 가는 합은 FP32입니다. 가중치가 8비트면 `hifi2`로도 가중치의 모든 비트를 쓰고, 곱하는 횟수는 절반입니다.

```python
run = tt_forge.compile(model, (x,), options={"experimental-weight-dtype": "bfp_bf8", "compute-cfg-math-fidelity": "hifi2"})
```

정확도를 위해 두 설정을 리눅스의 TT-Forge와 다르게 두었습니다. `compute-cfg-packer-l1-acc`는 켰습니다. 끄면 큰 합성곱에서 나눠 더한 합이
비트를 잃습니다. `compute-cfg-math-approx-mode`는 껐습니다. 켜면 softmax 안의 빠른 지수 계산이 최대 4% 틀립니다. 카드의 곱셈기는 FP32 숫자에서
맨 앞 1 다음의 10비트까지 받으므로, 곱셈의 답은 세 자리쯤까지 맞습니다.

GELU, (마지막 차원에 대한) LayerNorm, `scaled_dot_product_attention`(어텐션)은 풀리지 않고 그대로 tt-mlir에 갑니다. tt-mlir은 그중 어텐션을 행렬 곱셈과
softmax로 풀어 씁니다. TT-NN의 어텐션 전용 계산이 16비트와 8비트 숫자만 받기 때문입니다. 그러면 입력이 길 때 메모리가 많이 듭니다(머리마다,
위치 둘의 짝마다 점수 하나). 모델이 BFLOAT16이고 머리 하나의 너비가 32의 배수이면 전용 계산을 그대로 쓰게 할 수 있습니다.

```python
model = model.to(torch.bfloat16)
run = tt_forge.compile(model, (x.to(torch.bfloat16),), options={"enable-ttnn-decomposition-pass": "false"})
```

## 직접 빌드하기

먼저 [tt-mlir 이식판의 안내](https://github.com/SoakLab/tt-mlir/blob/windows/windows/README.ko.md)대로 `ttmlir-opt`와 `ttmlir-translate`를
만듭니다. 그다음:

```bat
git clone -b windows https://github.com/SoakLab/tt-forge.git C:\tf\src
py -3.13 C:\tf\src\windows\make_wheel.py <tt-mlir 폴더> <그 빌드 폴더> <그 도구 폴더> C:\tf\wheels
```

## 확인한 것

p150a 한 장을 꽂은 PC 한 대에서 확인했습니다(펌웨어 19.18, 코어 120개 가운데 ttnn이 110개를 씀, tt-wind 100.4.8.0, 윈도우 11).

- **공개된 가중치를 넣은 모델 두 가지.** 카드의 답과 PC의 답(PyTorch, FP32)이 얼마나 같은지를 상관 계수(1이면 똑같음)로 보면,
  사진을 숫자로 바꾸는 DINOv2-small은 0.99989, 글을 숫자로 바꾸는 multilingual-e5-base는 0.99995입니다. 세 번 재서 한 번 계산에
  23~28ms와 23~33ms가 걸렸고, 같은 PC의 CPU(코어 6개)로는 45~66ms와 102~108ms입니다.
- **함수 하나씩**: PyTorch 프로그램 158개는 모두 맞았습니다. JAX 프로그램은 55개 가운데 52개가 맞고, `erfinv`, `lgamma`, `scan` 셋은
  오류를 내고 멈춥니다.
- **torchvision의 영상 모델 16가지**를 원래 크기로: ResNet, MobileNet, EfficientNet, ConvNeXt, ViT, Swin, DenseNet, MaxViT, DeepLabV3 등.
  가중치는 아무 수나 넣었습니다. 상관 계수는 ConvNeXt, ViT, Swin, SqueezeNet이 0.9999보다 크고, 열 가지는 0.96~0.9999, DeepLabV3와 FCN은 0.82~0.83입니다. PC에서도 곱할 숫자를 카드처럼 10비트로 자르면 이 둘은 0.90~0.91이 됩니다.
- **Hugging Face Transformers의 모델 19가지**를 작은 크기로, 아무 가중치나 넣어서: BERT, GPT-2, Llama, Mistral, Qwen, Gemma, Phi, T5, CLIP,
  Whisper, SegFormer 등. 18가지가 맞고 상관 계수는 0.99999보다 큽니다. wav2vec2는 오류를 내고 멈춥니다.

직접 확인하려면 이 저장소의 `windows/tests` 폴더에서 이렇게 합니다.

```bat
pip install pytest
pytest test_convert.py    :: 모델을 바꾸는 것까지만 봅니다. 카드가 없어도 됩니다.
pytest test_card.py       :: 카드의 답을 PC의 답과 견줍니다.
```

확인하지 않은 것: p100, p300, tt-forge-models의 모델 800가지.

## 안 되는 것

- **카드 여러 장**과 `torch_xla`로 쓴 프로그램. 원본의 `demos` 폴더에 있는 프로그램은 위의 방식으로 바꿔야 합니다.
- 이 컴파일러를 거친 **학습**. 학습은 TT-Train이나 직접 쓴 TT-NN 코드로 할 수 있습니다.
- 부를 때마다 모양이 바뀌는 입력. 모양마다 한 번씩 컴파일해야 합니다.
- 모델 안의 반복문(`lax.scan`, `lax.while_loop`)과, 바꿀 자리를 돌려 봐야 아는 `lax.dynamic_update_slice`.
- JAX의 함수 가운데 숫자의 비트를 직접 다루는 것(`erfinv`, `nextafter`)과 JAX가 PC에 맡기는 것(`gammaln`).
- JAX 모델 안에서 만드는 난수. 반복문이 있어야 합니다.
- 아주 넓은 필터를 쓰는 1차원 합성곱. 예를 들어 wav2vec2의 폭 128짜리 필터는 코어 하나의 메모리보다 커서 TT-NN이 오류를 내고 멈춥니다.
- `int8`이나 `int16`의 범위를 벗어난 수를 그 형식으로 바꿀 때, 한 바퀴 돌아 작은 수가 되지 않습니다.

## 묻거나 알리기

이 저장소의 [이슈](https://github.com/SoakLab/tt-forge/issues)에 한국어나 영어로 남겨 주세요. Tenstorrent는 이 윈도우판을 지원하지 않습니다. 실행한 명령, 오류 글 전체,
윈도우와 드라이버와 꾸러미의 버전을 함께 적어 주시면 도움이 됩니다.

## 라이선스

이 폴더는 Apache License 2.0입니다. 설치 파일에는 tt-mlir, StableHLO, Shardy, FlatBuffers(Apache License 2.0)와 LLVM(LLVM 예외가 붙은
Apache License 2.0)의 코드가 든 프로그램이 들어 있고, 라이선스 글도 함께 들어 있습니다.
