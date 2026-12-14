# JointKV

**Budget-Aware KV Cache Residency and Prefetching for Memory-Constrained LLM Inference**

[Introduction](#introduction) · [Results](#results) · [Reproduction](#reproduction) · [Fixed-budget results](docs/figures/matched.csv) · [14B budget evaluation](docs/figures/summary.csv)

## Introduction

When GPU memory can hold only part of the key–value (KV) cache, which reduces decoding latency more, keeping one more layer on the GPU or fetching data one layer earlier?

JointKV implements layer-wise KV cache offloading in Hugging Face Transformers. Model weights and the KV states of selected layers stay on the GPU. Host memory holds the full KV states of the remaining layers. Separate CUDA streams handle prefetching and writeback. JointKV preserves FP16 KV precision and the original attention computation and requires no training.

JointKV uses the GPU memory budget and a separate calibration text to select three parameters. **R** counts GPU-resident layers, **D** measures prefetch distance in physical decoder layers, and **P** specifies which layers stay resident. JointKV can adjust the prefetch distance at runtime. When the budget changes, it weighs the cost of migrating KV states against the expected savings over the remaining decode steps.

**Key finding.** On Qwen2.5-14B with an 8,192-token input, batch size 1, and a 512 MiB incremental GPU memory budget, trading one resident layer for one additional prefetch slot increased traffic by **2.63%** in each direction. Even with roughly 64 MiB of extra traffic per step, median decoding latency fell **5.43%**, from **1,020.79 to 965.35 ms** per step. More of the transfer time overlapped GPU computation.

## Results

### 1. How should a fixed budget be split between residency and prefetching?

We compared five configurations with uniform placement, online adaptation disabled, and `R + D = 11`. This constraint fixes the number of planned slots. We measured peak memory separately. The table shows results for Qwen2.5-14B with an 8K input and batch size 1. Lower time per output token (TPOT) means faster decoding. H2D and D2H denote host-to-device and device-to-host transfers.

| Resident layers R | Prefetch distance D | TPOT (ms/step) ↓ | Peak increase (MiB) | H2D (MiB/step) | D2H (MiB/step) | Copy–compute overlap |
|---:|---:|---:|---:|---:|---:|---:|
| 11 | 0 | 1,313.49 | 440.60 | 1,184.4 | 1,184.6 | 15.63% |
| 10 | 1 | 1,020.79 | 433.05 | 1,216.4 | 1,216.6 | 61.94% |
| **9** | **2** | **965.35** | **433.04** | **1,248.5** | **1,248.6** | **72.42%** |
| 8 | 3 | 980.07 | 433.04 | 1,280.5 | 1,280.6 | 73.04% |
| 7 | 4 | 1,001.46 | 433.04 | 1,312.5 | 1,312.6 | 70.55% |

R9/D2 was faster than R10/D1 in all eight paired timing blocks. The median within-block difference was −50.16 ms, with a paired 95% bootstrap interval of [−60.47, −37.99] ms. This interval reflects repeated measurements on a fixed document. The data do not establish a consistent ranking between R9/D2 and R8/D3.

![Latency, copy–compute overlap, and wait time across five workloads and prefetch distances](docs/figures/sweep.png)

### 2. Why can moving more data reduce latency?

An additional R9/D1 control separates the effects of residency and prefetch distance. In paired runs without the profiler, reducing R from 10 to 9 at D=1 **added 23.81 ms per step** on average. Keeping the same nine layers resident and increasing D from 1 to 2 then **saved 70.43 ms per step** on average. Starting transfers earlier more than offset the cost of moving the extra layer.

![Nsight Systems timeline showing GPU kernels and overlapping H2D and D2H transfers](docs/figures/timeline.png)

The timeline shows the first 220 ms of the second decode step in one matched trace block. The table reports mean paired differences across four complete Nsight Systems trace blocks, calculated as R9/D2 minus R10/D1.

| Time component | Change (ms/step) | Interpretation |
|---|---:|---|
| GPU kernel execution | +36.51 | Kernels ran longer. |
| Copy time outside kernels | **−86.75** | Total copy time increased by 1.03 ms, while copy time overlapping kernels increased by 87.78 ms. |
| Other non-overlapping activity | ≈0 | The change was negligible. |
| Gaps with no recorded GPU activity | −1.11 | Gaps shortened slightly. |
| **Total trace window** | **−51.35** | The reduction in exposed copy time outweighed the increase in kernel time. |

Increasing D from 2 to 3 reduced median compute-stream wait time from 34.32 to 1.14 ms. Yet copy time outside kernels stayed near 245 ms, and kernel time increased. **Minimizing stream wait time alone can select a slower configuration.** Wait intervals can overlap the components above, so adding them to the total would double-count time.

### 3. Does the result hold across models and workloads?

| Model | Input tokens | Batch size | Budget (MiB) | R10/D1 (ms/step) | R9/D2 (ms/step) | Blocks won by R9/D2 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-14B | 4,096 | 1 | 512 | 618.84 | **572.80** | 6/7 |
| Qwen2.5-14B | 4,096 | 2 | 1,024 | 4,433.39 | **4,367.12** | 9/11 |
| Qwen2.5-14B | 8,192 | 1 | 512 | 1,020.79 | **965.35** | 8/8 |
| Qwen2.5-7B | 8,192 | 1 | 512 | 322.28 | **307.87** | 5/5 |
| Llama-3.1-8B | 8,192 | 1 | 512 | 549.08 | **542.89** | 3/5 |

R9/D2 had the lowest median latency on all five workloads, although the paired interval for Llama-3.1-8B included zero. For Qwen2.5-14B with 4K inputs and batch size 2, overlap was already 98.08% at D=1 and fell to 97.77% at D=2. The increase in overlap observed for a single 8K request cannot explain the batched result.

### 4. How well does calibration select a configuration?

We timed this Qwen2.5-14B budget evaluation separately from the fixed-slot sweep. All runs used an 8K input and batch size 1. The fixed policy combines partial residency with a fixed prefetch distance. JointKV selected its configuration using a separate calibration text. Latencies are in ms per decode step.

| Output tokens | Budget (MiB) | HF Offloading | Fixed policy | JointKV | Selected R/D/P |
|---:|---:|---:|---:|---:|---|
| 8 | 256 | 1,222.2 | 1,115.2 | **1,066.1** | 1/2/uniform |
| 8 | 512 | 1,222.2 | 980.5 | **942.2** | 9/2/uniform |
| 8 | 1,024 | 1,222.2 | 873.8 | **669.8** | 25/2/uniform |
| 8 | 2,048 | 1,222.2 | 873.8 | **355.2** | 48/0/uniform |
| 8 | 4,096 | 1,222.2 | 873.8 | **370.7** | 48/0/uniform |
| 128 | 512 | 1,244.2 | **1,001.9** | 1,039.8 | 10/1/back |

![Qwen2.5-14B decoding throughput across memory budgets for eight output tokens](docs/figures/budget.png)

- **Generation length matters.** At 512 MiB, JointKV was slower than the fixed policy for 128 output tokens. Short calibration runs can miss the best configuration for longer generations. Both 2,048 and 4,096 MiB allowed all layers to stay resident, so the extra memory left the execution plan unchanged.
- **Correctness and migration.** Across 12 workloads, all 600 evaluation records, including the Hugging Face (HF) references, matched the reference output for their block. In 14 reconfiguration checks, the maximum absolute logit error was zero, and greedy tokens and KV states matched at every layer. We recorded 75 KV migrations and no budget violations during the observed decode phases. The experiments used predefined budget changes.

### Measurement scope

- **Hardware and budget.** We used one RTX 3080 Ti Laptop GPU (16 GiB) over PCIe Gen4 ×8 on Ubuntu 22.04 under WSL2. We capped the PyTorch allocator at 12 GiB. Each reported budget covers the increase in active GPU memory after model loading, including the decode workspace.
- **Inputs and precision.** We used LongBench documents and long passages from PG-19, with separate documents for calibration and evaluation. We used bitsandbytes NF4 double quantization for weights, FP16 for KV states, and PyTorch SDPA for attention.
- **Timing.** Timing began after restoring a snapshot from a real prefill run, excluding both prefill and restoration. The snapshot logits supplied the first token, so generating N tokens required N−1 timed forward passes. We averaged step latency within each run and reported the median across runs. At batch size 2, each step covers the entire batch.
- **Clock matching.** Of 498 records in the fixed-slot sweep, 324 met the matching criteria, including 216 unprofiled timing records and 108 Nsight traces. A complete block required sampled GPU core and memory clocks of 810 MHz and a PCIe Gen4 ×8 link for all six configurations. Clocks were unlocked. These results describe one GPU operating at low frequencies. The trace decomposition uses paired means, which cannot be subtracted directly from unprofiled medians.

[Fixed configurations](docs/figures/matched.csv) · [Paired comparisons](docs/figures/paired.csv) · [Budget and ablation results](docs/figures/summary.csv) · [Reconfiguration checks](docs/figures/correctness.csv)

## Development and maintenance

JointKV uses Python 3.11 and an editable installation. Run commands from the repository root. Keep raw data, logs, and models out of Git. These commands check dependencies and configuration without loading a model.

```bash
source .venv/bin/activate
jointkv doctor
jointkv validate --config configs/benchmark.yaml --model qwen7b
jointkv run --help
```

- `cache/` and `policy.py` manage layer placement, prefetch distance, and migration costs. `runtime/` runs and times forward passes. `integration/` contains the Transformers patch.
- `benchmark/` handles candidate configurations, individual runs, and result logging. `experiments/` provides experiment entry points. `workflows/` coordinates runs, budgets, and processes.
- `profiling/` collects and parses GPU events. `analysis/` computes statistics and generates figures.

Command-line arguments override YAML settings. Running `jointkv run --config configs/benchmark.yaml --run-dir results/my-run` starts real model inference and writes `measurements.jsonl` and `manifest.json` to a new directory. The command stops if the directory already exists to avoid mixing results.

[GitHub Actions](.github/workflows/ci.yml) checks code, shell syntax, and CLI configuration on pushes and pull requests. To run CPU unit and integration tests, trigger the workflow manually and select `cpu_tests`. CI skips GPU experiments and regression tests that require local Nsight traces.

## Reproduction

Follow the [step-by-step reproduction guide](docs/reproduction.md) for environment setup, data preparation, GPU profiling, budget sweeps, ablations, and migration checks.

To verify the published tables on CPU, install [uv](https://docs.astral.sh/uv/) and run this command from the repository root.

```bash
uv run --no-project --isolated --python 3.11.15 \
  --with numpy==2.4.6 --with pandas==3.1.2 --with matplotlib==3.11.2 \
  python scripts/replay_records.py
```

The [archived measurements](docs/records/) include all 498 fixed-allocation records before clock filtering, 600 measured 14B trials, calibration records, telemetry, and migration checks. The replay checks ten CSV tables and prints the output directory. It requires no GPU or model downloads. Raw Nsight databases, model weights and datasets stay local.
