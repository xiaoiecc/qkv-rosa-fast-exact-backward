# Hard QKV-ROSA

[简体中文](README.zh-CN.md) · [Training derivation](docs/subset.md) · [Exact bit credits](docs/causal-interval-credit.md) · [Research & reproduction](research/README.md)

QKV-ROSA finds the longest matching suffix in the causal key history, breaks ties by the latest endpoint and reads the following value. An empty match has a learned payload. This repository implements the hard read on CPU and exposes two distinct training objectives.

| Goal | Python API | What the backward computes |
| --- | --- | --- |
| Train the Q/K/V projections directly | `SubsetQKVRosa` with `SubsetStep` | Integrates joint perturbations over all suffix lengths and nonempty bit subsets. Uses a conditional candidate readout as a surrogate. |
| Measure the effect of each hard bit flip | `NBitQKVRosa(…, credit_order="first")` | Projects each exact single-bit output change onto the incoming adjoint. The logit mapping is a separate step. |

Both use the same CPU core. The joint update has one execution path, with no Witness initialization, margin sort, sign slope or QKV learning rate.

## Install

From the checkout, use Python 3.10+ and a C++17 compiler. Install a compatible PyTorch build first if you need a particular distribution.

```bash
python -m pip install .
python examples/quickstart.py
```

First use builds the native library from the bundled sources. Set `CXX` to select a compiler. On Windows use an x64 Visual Studio developer shell or set `CXX` to a compatible MinGW compiler. The default cache is under `$XDG_CACHE_HOME/qkv-rosa` (normally `~/.cache/qkv-rosa`) or `%LOCALAPPDATA%\qkv-rosa` on Windows. Set `ROSA_CACHE_DIR` to use a different writable directory.

## One joint update

```python
import torch
from qkv_rosa import SubsetQKVRosa, SubsetStep

model = SubsetQKVRosa(channels=32, n_bits=8)
qkv = SubsetStep(model)
other = torch.optim.AdamW(qkv.other_parameters(model), lr=0.003)
x, target = torch.randn(2, 3, 64, 32)

qkv.zero_grad()
other.zero_grad(set_to_none=True)
loss = (model(x) - target).square().mean()
loss.backward()
other.step()
qkv.step()
```

Inputs have shape `[batch, time, channels]` on CPU in float32 or float64. The width `n_bits` must divide `channels` and be in 1–64. Set up any tied modules before creating the optimizers. Use one combined backward and checkpoint the model and both optimizers. AdamW here updates the remaining continuous parameters.

For the ordinary PyTorch layer, [the integration guide](conv_rosa_transformer/README.md) explains the default selected-pair rule and how to request single-bit or complete pair credits. Existing `conv_rosa_transformer` imports remain valid.

## What the experiments show

Across eight tasks and 16 paired seeds per task, the following counts compare **task means** at unit-row initialization. Speedups are geometric means for a full training step on one CPU thread.

| PyTorch baseline | Lower full-run training loss | Lower late training loss | Lower validation loss | Step speedup |
| --- | ---: | ---: | ---: | ---: |
| Soft VJP | 8/8 | 7/8 | 8/8 | 2.07× |
| Narrow Soft VJP | 8/8 | 6/8 | 7/8 | 2.06× |

The small code model's paired validation intervals include zero. Narrow Soft wins on retrieval classification at validation. The joint kernel uses quadratic time and linear scratch space in sequence length at fixed width. On random QKV it beat the previous Subset kernel in 28/28 cases and Witness in 8/28. The measurements cover these CPU implementations only. See [tables, counterexamples and numerical sensitivity](docs/subset.md) and [raw data](research/results/).

## Verify and explore

```bash
python tests/run.py --exhaustive
python research/report_reach.py
```

The exhaustive C++ oracles use a GCC/Clang-compatible compiler. The report checks the archived results without retraining. Repeating the historical comparisons requires a full Git clone.

- [Test coverage](tests/README.md) and [benchmark commands](benchmarks/README.md)
- [Python and native source map](conv_rosa_transformer/README.md), [C API](docs/native-api.md) and [standalone C++ example](examples/native_training.cpp)
- [Exact interval algorithm](docs/causal-interval-credit.md), [measurements](docs/causal-interval-results.md) and [earlier subquadratic construction](ALGORITHM.md)
- [Research history and pinned comparisons](research/README.md)

## Attribution and license

The QKV-ROSA forward architecture comes from **Bo Peng (BlinkDL)** and the [RWKV-LM RWKV-v8 examples](https://github.com/BlinkDL/RWKV-LM/tree/main/RWKV-v8), including `samx_qkv_slow` / `ROSA_QKV_B_1bit` in [251024_rosaQKV_run.py](https://github.com/BlinkDL/RWKV-LM/blob/main/RWKV-v8/251024_rosaQKV_run.py). This independent implementation supports n-bit hard symbols, a learned empty payload, and complete single-bit counterfactual credits.

Copyright 2026 xiaoiecc. Licensed under the [MIT License](LICENSE).
