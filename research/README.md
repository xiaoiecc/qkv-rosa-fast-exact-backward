# Training studies and reproducibility

[English quickstart](../README.md) · [中文快速入门](../README.zh-CN.md) · [Full derivation and experiments](../docs/subset.md)

## Joint subset training

The implementation lives in [subset.py](../conv_rosa_transformer/subset.py) and [subset.h](../conv_rosa_transformer/csrc/subset.h). The research scripts here supply experiments and comparison methods. The installed training layer runs independently of this directory.

After installing the package, run this command at the repository root to validate the stored CSV grids, paired outcomes, intervals, timings and errors.

```bash
python research/report_reach.py
```

| Question | Runner | Records |
| --- | --- | --- |
| How does training compare across 16 seeds per task? | [benchmark_reach.py](benchmark_reach.py) | [Joint](results/reach-current.csv), [six controls](results/reach-previous.csv) |
| How sensitive is the result to rounding? | [subset_rounding.py](subset_rounding.py) | [Scale checks](results/reach-rounding.csv) |
| Can the classification failure be replayed? | [reach_failure.py](reach_failure.py) | [Intervention](results/reach-failure.csv) |
| How long does a complete training step take? | [time_reach.py](time_reach.py) | [Interleaved timings](results/reach-timing.csv) |
| What changes on random packed streams? | [benchmark_reach_kernel.py](benchmark_reach_kernel.py) | [Kernel timings](results/reach-kernel.csv) |

For a fresh run follow [the reproduction procedure](../docs/subset.md#7-复现) in a full clone. [The byte task](shift_code_lm.py) reads the C++ corpus at [639c3cf](https://github.com/xiaoiecc/qkv-rosa-fast-exact-backward/tree/639c3cfc2475124b89bbde25107fbba40ca3b012). The previous sorted update is pinned at [58bc3d6](https://github.com/xiaoiecc/qkv-rosa-fast-exact-backward/tree/58bc3d64e18532d6c8182161f9b7200f6fe75dea). The two revisions are ancestors of this revision. The standard report reads tracked files. Pass `--directory` when comparing a fresh result directory.

## Earlier work

| Topic | Derivation and measurements |
| --- | --- |
| Suffix mask and winner models | [Witness](../docs/witness.md), [shared shift](../docs/shift.md), [paired erasures](../docs/paired-erasures.md) |
| Realizable updates and loss | [Projection paths](../docs/projection-path.md), [crossings](../docs/crossings.md), [slope study](../docs/crossings-results.md), [plane results](../docs/plane-results.md) |
| Competition among matches | [Competition](../docs/competition.md), [winner horizon](../docs/winner-horizon.md), [sparse erasures](../docs/sparse-erasures.md) |
| Mixed finite changes | [Complete pairs](../docs/complete-pairs.md), [training baseline](../docs/complete-pairs-results.md) |
| Single flips and selected pairs | [Causal intervals](../docs/causal-interval-credit.md), [CPU results](../docs/causal-interval-results.md), [earlier subquadratic proof](../docs/subquadratic-proof.md) |

Earlier references in the [study overview](https://github.com/xiaoiecc/qkv-rosa-fast-exact-backward/blob/b4f64b7ad04cc3a49a630ae16b7cb0f8af372725/README.md) and the raw data refer to their recorded revisions. For historical comparisons, the closed pull requests retain the exact heads independently of branch names.

| PR | Archived revision | Scope |
| --- | --- | --- |
| [#8](https://github.com/xiaoiecc/qkv-rosa-fast-exact-backward/pull/8) | `8b4aa4c` | Period overlap |
| [#9](https://github.com/xiaoiecc/qkv-rosa-fast-exact-backward/pull/9) | `44f6e23` | Counterfactual history sweeps |
| [#10](https://github.com/xiaoiecc/qkv-rosa-fast-exact-backward/pull/10) | `c3a9368` | Random QKV |
| [#11](https://github.com/xiaoiecc/qkv-rosa-fast-exact-backward/pull/11) | `b763899` | Unified suffix credit |
| [#12](https://github.com/xiaoiecc/qkv-rosa-fast-exact-backward/pull/12) | `7059000` | Bigram work baseline in the interval study |
| [#13](https://github.com/xiaoiecc/qkv-rosa-fast-exact-backward/pull/13) | `f601348` | Interval credit |
| [#14](https://github.com/xiaoiecc/qkv-rosa-fast-exact-backward/pull/14) | `36268fd` | Earlier packaging proposal |

For example, fetch the comparison used by the interval study with `git fetch origin refs/pull/12/head` and check `git rev-parse FETCH_HEAD` before creating a separate worktree.
