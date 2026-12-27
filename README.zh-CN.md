# 硬 QKV-ROSA

[English](README.md) · [联合扰动的推导与实验](docs/subset.md) · [单比特精确反向](docs/causal-interval-credit.md) · [研究与复现](research/README.md)

给定查询后缀，QKV-ROSA 在此前的键序列里找最长匹配。长度相同时选最近的一次，再读匹配末端之后的值。没有匹配时，读取可学习的空值。前向始终按这个离散规则执行。

| 目标 | Python 接口 | 反向计算 |
| --- | --- | --- |
| 直接训练 Q、K、V 投影 | `SubsetQKVRosa` 与 `SubsetStep` | 对所有后缀长度和非空位子集的联合扰动积分，以成功候选的条件均值提供训练信号 |
| 测量每一位单独翻转的影响 | `NBitQKVRosa(…, credit_order="first")` | 将每个单比特翻转产生的硬输出差投影到传入的梯度上，随后单独映射到连续参数 |

两者共用一个 CPU 核心。联合更新对所有输入使用同一条计算路径，去掉了 Witness 初始方向、余量排序、符号斜率和 QKV 投影学习率。对候选分布的积分是精确的，对原始硬赢家的训练信号仍是代理估计。

## 安装

需要 Python 3.10 以上版本（含 3.10）及 C++17 编译器。若需要特定版本的 PyTorch，请先安装它。在仓库根目录执行以下命令。

```bash
python -m pip install .
python examples/quickstart.py
```

首次调用时从包内源码编译。可通过 `CXX` 选择编译器。Windows 可使用 Visual Studio x64 开发者命令行或通过 `CXX` 指定兼容的 MinGW 编译器。缓存默认放在 `$XDG_CACHE_HOME/qkv-rosa`（通常为 `~/.cache/qkv-rosa`）或 Windows 的 `%LOCALAPPDATA%\qkv-rosa`，可通过 `ROSA_CACHE_DIR` 指定其他可写目录。

## 完成一步联合更新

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

输入形状为 `[批量, 序列长度, 通道数]`，支持 CPU 上的 float32 和 float64。每组位宽 `n_bits` 取 1 到 64 且必须整除通道数。共享模块应在构造优化器前绑定。每步合并损失后做一次反向，保存模型和两个优化器的状态。示例中的 AdamW 只更新其余连续参数。

普通 PyTorch 层的默认行为、单翻及完整成对扰动接口见[实现说明](conv_rosa_transformer/README.md)。原有的 `conv_rosa_transformer` 导入仍然可用。

## 实验结果与边界

共 8 个任务，每项 16 个配对种子。表中统计单位行初始化下，联合更新取得更低**任务平均损失**的任务数。加速比为单线程 CPU 完整训练一步的几何平均值。

| PyTorch 对照 | 全程训练 | 末段训练 | 验证 | 整步加速 |
| --- | ---: | ---: | ---: | ---: |
| Soft VJP | 8/8 | 7/8 | 8/8 | 2.07× |
| 窄版 Soft VJP | 8/8 | 6/8 | 7/8 | 2.06× |

小型代码语言模型的验证损失配对区间包含零，检索分类的验证损失由窄版 Soft 胜出。位宽固定时，联合积分内核的时间随序列长度二次增长，额外空间线性增长。随机 QKV 上，内核比旧版 Subset 快的有 28/28 项，比 Witness 快的有 8/28 项。结论只覆盖实测的 CPU 实现。详见[完整数据、反例和浮点敏感性](docs/subset.md)与[原始记录](research/results/)。

## 检查与复现

```bash
python tests/run.py --exhaustive
python research/report_reach.py
```

穷举检查中的独立 C++ 程序需要兼容 GCC 或 Clang 的编译器。报告脚本从已提交的记录重算统计量。重新训练历史对照需完整的 Git 历史。

- [测试覆盖](tests/README.md)与[基准命令](benchmarks/README.md)
- [源码导航](conv_rosa_transformer/README.md)、[C 接口](docs/native-api.md)与[独立 C++ 示例](examples/native_training.cpp)
- [当前精确算法](docs/causal-interval-credit.md)、[实测](docs/causal-interval-results.md)与[早期次二次算法的推导](ALGORITHM.zh-CN.md)
- [研究历史与复现版本](research/README.md)

## 来源与许可

QKV-ROSA 的前向结构来自 **Bo Peng（BlinkDL）** 的 [RWKV-v8 示例](https://github.com/BlinkDL/RWKV-LM/tree/main/RWKV-v8)，包括 [251024_rosaQKV_run.py](https://github.com/BlinkDL/RWKV-LM/blob/main/RWKV-v8/251024_rosaQKV_run.py) 中的 `samx_qkv_slow` 和 `ROSA_QKV_B_1bit`。本仓库独立实现多比特硬符号、可学习空值及单比特反事实贡献。

版权所有 © 2026 xiaoiecc，按 [MIT 许可证](LICENSE) 发布。
