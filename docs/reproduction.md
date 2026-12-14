# Reproducing JointKV

Start with the CPU replay if you want to verify the reported numbers. Run the GPU experiments to collect new evidence on your own hardware. Both paths use the analysis modules under [src/jointkv/analysis](../src/jointkv/analysis).

## 1. Install the tools and clone the repository

Use Bash on Linux or Ubuntu 22.04 under WSL2. On WSL, keep the checkout on the Linux filesystem. The commands below assume a fresh checkout. If you already have the repository, start at its root.

```bash
sudo apt-get update
sudo apt-get install -y git curl ca-certificates python3-venv
python3 -m venv "$HOME/.local/share/jointkv-tools"
"$HOME/.local/share/jointkv-tools/bin/python" -m pip install uv
export PATH="$HOME/.local/share/jointkv-tools/bin:$PATH"
uv --version
git clone https://github.com/Chufeng-Jiang/JointKV-Budget-Aware-KV-Cache-Residency-and-Prefetching-for-LLM-Inference.git JointKV
cd JointKV
git rev-parse HEAD
```

Keep the commit ID with your measurements. In a new shell, repeat the PATH export if you installed uv as shown above.

## 2. Replay the published measurements on CPU

Run this command from the repository root. It creates an isolated Python environment with just the analysis dependencies. Initial setup needs network access for Python and packages. It requires no NVIDIA driver, PyTorch, model weights, or dataset download.

```bash
uv run --no-project --isolated --python 3.11.15 \
  --with numpy==2.4.6 --with pandas==3.1.2 --with matplotlib==3.11.2 \
  python scripts/replay_records.py
```

The first line from the script gives a fresh temporary directory. It leaves the generated files there for inspection. A successful run prints **10 Verified lines** and exits with status zero. The script checks table contents, including row order, with relative and absolute tolerances of `1e-9` for numeric values. The two output directories are relative to the printed path.

| Output | What to check |
|---|---|
| `results/rd11/blocks.csv` and `matched_trials.csv` | 498 measurements before filtering, 324 retained across 54 complete blocks. Of those measurements, 216 are timings and 108 are traces. |
| `results/rd11/matched.csv` and `paired.csv` | For `14-8192-1`, compare R10/D1 and R9/D2. Median TPOT falls from 1,020.79 to 965.35 ms. The paired median difference is −50.16 ms. |
| `results/extension/summary.csv` | At 8K, batch 1 and 512 MiB, JointKV records 942.2 ms per step for eight output tokens and 1,039.8 ms for 128. |
| `results/extension/audit.csv` | Sum the physical trial counts across 12 cases. There are 600 trials, 600 output matches, 75 nonzero migrations and zero recorded phase violations. |
| `results/extension/correctness.csv` | All 14 stored checks have zero maximum absolute logit error and matching KV states and greedy tokens. |

The replay also generates `sweep.png` and `budget.png`. It does not reconstruct the event timeline or rerun attention. The profiler databases, KV tensors and logits are excluded. Output comparisons use stored SHA-256 digests. The logit and KV checks summarize recorded outcomes. Fresh verification requires GPU runs.

### Record layout

- [trials.csv](records/trials.csv) contains one row per fixed-allocation run before clock filtering. The model size, context and batch are encoded in `work`. `kind=time` identifies unprofiled latency runs and `kind=trace` identifies Nsight runs. Token IDs, document IDs and model paths were removed. [blocks.csv](records/blocks.csv) lists both included and excluded blocks. [kernel_groups.csv](records/kernel_groups.csv) preserves the kernel breakdown from the original traces.
- [extension.jsonl.gz](records/extension.jsonl.gz) contains one JSON array per line in the form `[case, kind, fields]`. The case encodes input length, batch size and output length. Kinds are `cal`, `eval`, `verify` and `skip`. Negative repeats are warmups. Evaluation output IDs were replaced with SHA-256 hashes of compact JSON arrays. All twelve archived cases finished. The replay restores their completion markers.
- `gpu.csv.gz` and `resume.csv.gz` preserve GPU telemetry for the original and resumed runs. [restart.csv](records/restart.csv) separates the 4K, batch 2, 128-output measurements across the interruption. Treat pooled timings for that case as descriptive.
- [coverage.csv](records/coverage.csv), [audit.csv](records/audit.csv), [migration.csv](records/migration.csv) and [skips.csv](records/skips.csv) track workload coverage, physical trials, migration decisions and infeasible budgets. One execution can contribute to several budget rows. Count trials with `audit.csv`. Final aggregate tables are in [figures](figures/).

## 3. Install the GPU environment

The reference host used one RTX 3080 Ti Laptop GPU with 16 GiB VRAM and PCIe Gen4 ×8. The experiments cap the PyTorch allocator at 75% of device memory. The reported KV budget measures the incremental active allocation above the loaded model and includes the decode workspace. Allow space for the environment, about 20 GiB of models and roughly 32 GiB of original experiment outputs, plus download caches. Smaller runs need less storage.

Install a CUDA 12.4-compatible NVIDIA driver on the host. For WSL2, check GPU access inside Ubuntu before continuing. Use a separate checkout for new experiments if you already have results.

```bash
nvidia-smi
df -h .
free -h
```

```bash
uv venv --python 3.11.15 .venv
source .venv/bin/activate
mkdir -p vendor results logs profiling
git clone --depth 1 --branch v4.57.3 https://github.com/huggingface/transformers.git vendor/transformers
git -C vendor/transformers rev-parse HEAD
# Expected commit 47b0e478f324b54f177ea7998a0791870fdd0324
uv pip install -r requirements.lock \
  --extra-index-url https://download.pytorch.org/whl/cu124 \
  --index-strategy unsafe-best-match
uv pip install --no-deps -e .
python -m jointkv.integration.patch_transformers
jointkv doctor
```

### Verify the installation

```bash
python - <<'PY'
from pathlib import Path
import torch
import transformers
from transformers.cache_utils import JointKVCache

print(torch.__version__, torch.version.cuda, transformers.__version__)
print(transformers.__file__, JointKVCache.__name__)
assert Path(transformers.__file__).resolve().is_relative_to(Path("vendor/transformers").resolve())
assert torch.cuda.is_available()
print(torch.cuda.get_device_name(0))
PY
jointkv validate --config configs/benchmark.yaml --model qwen14b
```

Expect PyTorch 2.6.0+cu124 and Transformers 4.57.3. The patch modifies the local editable Transformers checkout and records hashes in `results/transformers_source.json`. If the import resolves elsewhere, reactivate the project environment and repeat the editable installation and patch commands.

## 4. Prepare the models and inputs

For a 14B-only run, skip the 7B and 8B downloads. The fixed-slot sweep needs Nsight Systems. The budget study alone can skip the Nsight installer. The extra data script prepares PG-19 for 16K inputs and also downloads ShareGPT. Skip that script for the 8K-only runs.

Use the recorded [model revisions](../configs/model-revisions.json). The preparation scripts resolve dataset revisions at download time. The original inputs used LongBench revision `5e628be450b7e67fb7ae6e201bd6d8f7056f7672` and PG-19 revision `4d28bd77e66947ad3835cf78ed7aaeb4dd87ad8b`. If you have the original prepared datasets, retain them and skip both preparation commands.

```bash
source .venv/bin/activate
python -m jointkv.data.download --model unsloth/Qwen2.5-14B-Instruct-bnb-4bit
python -m jointkv.data.download --model unsloth/Qwen2.5-7B-Instruct-bnb-4bit
python -m jointkv.data.download --model unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit
python -m jointkv.data.prepare_data
# The 16K experiments require PG-19
python -m jointkv.data.prepare_extra_data
bash scripts/install_nsight.sh
```

Check the prepared files against the original fingerprints. For LongBench alone, run only the first check.

```bash
head -1 docs/records/inputs.sha256 | sha256sum -c -
tail -1 docs/records/inputs.sha256 | sha256sum -c -
```

If a checksum differs, compare `datasets/source.json` and `datasets/pg19-source.json` with the revisions above. Record the new hashes and label the run as using different inputs unless you recover the original files.

## 5. Collect fixed-budget measurements

Use a fresh directory for each collection. Keep the same Bash session for the following commands. For the single 14B, 8K case, run only the first `prepare` command and replace `jointkv profile rd11` with `jointkv profile rd11 14-8192-1`. The default command collects all five workloads, using the settings in [allocation.yaml](../configs/allocation.yaml). The 14B runs restore prefill snapshots. The 7B and 8B runs perform their own prefill.

```bash
repo="$PWD"
export TZ=America/New_York
work=$(mktemp -d "$repo/jointkv-run.XXXXXX")
ln -s "$repo"/{models,datasets,configs,tools} "$work/"
cd "$work"
mkdir -p results logs profiling

jointkv extend 8192 1 8 5 prepare
jointkv extend 4096 1 8 5 prepare
jointkv extend 4096 2 8 5 prepare
jointkv profile rd11
python -m jointkv.analysis.rd11
```

The sweep compares five allocations with `R + D = 11` plus the R9/D1 control. Time runs supply TPOT. Trace runs supply overlap, exposed copy time and synchronization measurements. The collector writes JSONL, GPU telemetry, Nsight reports and SQLite exports under `results/rd11/`. Inspect the per-case logs if a capture fails.

The historical filter requires all six configurations in a block to have sampled core and memory clocks of 810 MHz and PCIe Gen4 ×8. The clocks were unlocked. The original collection included extra repetitions and resumed runs. A fresh sweep can yield different counts or no qualifying blocks. Inspect `trials.csv` before running the full historical report. If you have matching timing and trace blocks for all workloads, run `jointkv analyze rd11` from the run directory. For other hardware, report your own matching criteria and keep the results separate. The report templates include observations specific to the original machine.

## 6. Run the 14B policy evaluation

For a standalone budget evaluation, start in the repository root with the GPU environment active and create a work directory as shown below. If continuing from step 5, stay in `$work` and skip this block.

```bash
repo="$PWD"
work=$(mktemp -d "$repo/jointkv-run.XXXXXX")
ln -s "$repo"/{models,datasets,configs} "$work/"
cd "$work"
mkdir -p results/extension logs profiling
```

### Short and long generation

The positional arguments to `jointkv extend` are input length, batch size, output tokens and measured repetitions. The commands below compare 8 and 128 outputs for the same 8K workload. The analysis joins telemetry using US Eastern time. Keep the monitor running throughout both experiments. Use a fresh directory when repeating the comparison because the collector appends records.

```bash
(
  set -e
  export TZ=America/New_York
  nvidia-smi --query-gpu=timestamp,name,pstate,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.gr,clocks.mem \
    --format=csv -l 1 > results/extension/gpu.csv &
  monitor=$!
  trap 'kill "$monitor" 2>/dev/null || true' EXIT
  jointkv extend 8192 1 8 5
  jointkv extend 8192 1 128 5
)
jointkv analyze extension
```

### Full matrix, ablations and budget changes

To run all 12 workloads in place of the short comparison, keep `$repo` set to the checkout root. The driver collects telemetry and schedules nine short and three long workloads with five repetitions. The final argument is an eight-hour limit. A timeout can leave a partial matrix. Check each case log and `done` marker before interpreting the summary.

```bash
cd "$repo"
full=$(mktemp -d "$repo/jointkv-full.XXXXXX")
ln -s "$repo"/{models,datasets,configs,tools} "$full/"
cd "$full"
mkdir -p results logs
TZ=America/New_York python -m jointkv.workflows.run_extension 8
jointkv analyze extension
```

### Interpret the new results

Inspect `results/extension/coverage.csv` for missing cases and errors before using `summary.csv`. Compare HF, fixed and JointKV rows at equal context, batch, output length and budget. Read `R`, `D` and `P` alongside timing. The 128-token result at 512 MiB is a useful check for a reversal relative to short generation. Check `skips.csv` for infeasible policies and `audit.csv` for output mismatches and phase violations. The dynamic experiments use predefined budget changes. Inspect `migration.csv` for layer sets, byte counts and migration time.

The first output token comes from the restored snapshot logits. A run with N output tokens times N−1 decode forwards. Prefill and restoration are excluded. Batch latency covers the whole batch. Compare median TPOT from unprofiled trials separately from the mean paired trace differences. Stream wait intervals can overlap other activities, so adding them to the trace duration would double-count time.

## Troubleshooting

| Symptom | Action |
|---|---|
| `JointKVCache` import fails | Check the Python interpreter and the Transformers path in step 3. Use the pinned local checkout. |
| Missing 14B snapshot or document mismatch | Run the matching `prepare` command in the same work directory with the same input hashes. |
| Nsight binary missing | Run `bash scripts/install_nsight.sh` at the repository root and verify that the work directory links to `tools/`. The collector looks under `tools/nsight/`. |
| No matching clock blocks | Inspect the captured clock and PCIe columns. Keep unfiltered trials and report the hardware conditions. |
| Missing telemetry or inconsistent clocks | Check `gpu.csv` for samples spanning the evaluation timestamps and verify the timezone. |
| Out of memory | Record the failed configuration and available VRAM. Retry a smaller workload in a new directory and report it separately. |
| Replay comparison fails | Use the isolated command in step 2 and compare the first failing CSV with its archived counterpart. Leave the archived files unchanged. |
