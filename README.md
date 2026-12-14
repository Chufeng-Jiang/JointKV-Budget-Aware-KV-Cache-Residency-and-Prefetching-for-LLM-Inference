# JointKV

**Budget-Aware KV Cache Residency and Prefetching for Memory-Constrained LLM Inference**

[项目介绍](#introduction) · [实验结果](#results) · [复现步骤](#reproduction) · [固定预算数据](docs/figures/matched.csv) · [14B 预算评估](docs/figures/summary.csv)

## Introduction

当 GPU 显存只能容纳部分 KV Cache 时，多留一层历史 KV 和提前一层读取数据，哪一种能更快生成下一个 token？

JointKV 在 Hugging Face Transformers 中实现按层卸载。模型权重常驻 GPU，部分层的 KV 保留在显存中，其余层的完整 KV 存放在主机内存中。系统通过独立 CUDA 流预取和写回，保留原有注意力计算与 FP16 KV 精度，无需训练模型。

JointKV 根据显存预算和独立校准文本选择三个参数。**R** 表示 GPU 常驻层数，**D** 表示提前读取的物理层数，**P** 表示常驻层的位置分布。运行时可以调整预取距离。预算变化时，系统将迁移成本分摊到预计剩余解码步数，决定是否更换常驻集合。

**核心发现**　在 Qwen2.5-14B、8,192 个输入 token、batch 1 和 512 MiB 增量预算下，把一个常驻层的空间交给预取，每步双向传输量各增加约 **2.63%**，但解码延迟中位数从 **1,020.79 ms 降至 965.35 ms**，下降 **5.43%**。每步约多搬运 64 MiB 数据，更多传输与计算同时发生。

## Results

### 1. 同一预算下，常驻和预取如何分配？

固定均匀分布策略，关闭在线调整，比较五个满足 `R + D = 11` 的配置。这个约束固定了规划槽位数，实际显存峰值仍需单独测量。下表为 14B、8K、batch 1 的结果，越低的 TPOT 表示越快。

| 常驻层 R | 预取距离 D | TPOT (ms/步) ↓ | 峰值增量 (MiB) | H2D (MiB/步) | D2H (MiB/步) | 拷贝与计算重叠率 |
|---:|---:|---:|---:|---:|---:|---:|
| 11 | 0 | 1,313.49 | 440.60 | 1,184.4 | 1,184.6 | 15.63% |
| 10 | 1 | 1,020.79 | 433.05 | 1,216.4 | 1,216.6 | 61.94% |
| **9** | **2** | **965.35** | **433.04** | **1,248.5** | **1,248.6** | **72.42%** |
| 8 | 3 | 980.07 | 433.04 | 1,280.5 | 1,280.6 | 73.04% |
| 7 | 4 | 1,001.46 | 433.04 | 1,312.5 | 1,312.6 | 70.55% |

R9/D2 在 8 个配对计时轮次中均快于 R10/D1。轮内延迟差的中位数为 −50.16 ms，配对 bootstrap 95% 区间为 [−60.47, −37.99] ms。该区间描述固定文档上的重复测量。R9/D2 与 R8/D3 的差距尚不足以确定两者的稳定排名。

![在五种模型与负载组合下，预取距离对延迟、重叠率和等待时间的影响](docs/figures/sweep.png)

### 2. 为什么多传数据反而更快？

额外对照 R9/D1 将两项变化拆开。在无分析器的配对计时中，先保持 D=1，将 R 从 10 降至 9，平均每步**慢 23.81 ms**。随后固定相同的九个常驻层，将 D 从 1 增至 2，平均每步**快 70.43 ms**。收益来自提前发起传输，单纯减少常驻层会付出代价。

![Nsight Systems 原始事件时间线，展示内核执行与 H2D、D2H 拷贝的重叠](docs/figures/timeline.png)

图中展示一轮匹配轨迹的第二个解码步开头 220 ms。下表使用四轮完整 Nsight 轨迹的配对均值，方向为 R9/D2 减 R10/D1。

| 时间分量 | 每步变化 (ms) | 含义 |
|---|---:|---|
| 内核执行时间 | +36.51 | 内核运行更久 |
| 未被内核覆盖的拷贝时间 | **−86.75** | 拷贝总时长增加 1.03 ms，与内核重叠的时长增加 87.78 ms |
| 其他独占活动 | ≈0 | 变化可忽略 |
| 未记录到 GPU 活动的间隙 | −1.11 | 间隙略有缩短 |
| **轨迹窗口总时长** | **−51.35** | 未覆盖拷贝的降幅超过内核时间增幅 |

继续将 D 从 2 增至 3，计算流等待中位数从 34.32 ms 降到 1.14 ms，但未覆盖拷贝仍约为 245 ms，内核时间反而增加。**只看流等待时间，容易选到更慢的配置。** 等待时间可能与上表分量重合，不能再加到总时间中。

### 3. 不同模型和负载下能否复现？

| 模型 | 输入长度 | Batch | 预算 (MiB) | R10/D1 (ms/步) | R9/D2 (ms/步) | R9/D2 更快的轮次 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-14B | 4,096 | 1 | 512 | 618.84 | **572.80** | 6/7 |
| Qwen2.5-14B | 4,096 | 2 | 1,024 | 4,433.39 | **4,367.12** | 9/11 |
| Qwen2.5-14B | 8,192 | 1 | 512 | 1,020.79 | **965.35** | 8/8 |
| Qwen2.5-7B | 8,192 | 1 | 512 | 322.28 | **307.87** | 5/5 |
| Llama-3.1-8B | 8,192 | 1 | 512 | 549.08 | **542.89** | 3/5 |

R9/D2 在五组负载上的延迟中位数都最低，但 Llama 8B 的配对区间包含零。14B、4K、batch 2 在 D=1 时重叠率已经达到 98.08%，D=2 时为 97.77%。8K 单请求的解释不能直接推广到这个批量场景。

### 4. 校准策略能否选到好配置？

下面是独立的 14B 预算实验。输入为 8K、batch 1，单位为 ms/步。固定方案采用部分常驻和固定预取，JointKV 使用独立文本校准后选择配置。这组实验与上面的固定槽位扫描分开计时。

| 输出 token | 预算 (MiB) | HF Offloading | 固定方案 | JointKV | 选择的 R/D/P |
|---:|---:|---:|---:|---:|---|
| 8 | 256 | 1,222.2 | 1,115.2 | **1,066.1** | 1/2/uniform |
| 8 | 512 | 1,222.2 | 980.5 | **942.2** | 9/2/uniform |
| 8 | 1,024 | 1,222.2 | 873.8 | **669.8** | 25/2/uniform |
| 8 | 2,048 | 1,222.2 | 873.8 | **355.2** | 48/0/uniform |
| 8 | 4,096 | 1,222.2 | 873.8 | **370.7** | 48/0/uniform |
| 128 | 512 | 1,244.2 | **1,001.9** | 1,039.8 | 10/1/back |

![Qwen2.5-14B 短生成实验中不同显存预算下的解码吞吐量](docs/figures/budget.png)

- **长生成反转**　在 512 MiB 下，128 token 实验中 JointKV 慢于固定方案。短校准不能保证预测长生成的最佳配置。2,048 和 4,096 MiB 都选择了全常驻，额外预算没有改变执行计划。
- **正确性与迁移**　12 组负载共 600 条正式记录，含 HF 参考，输出均与同轮参考一致。14 条切换检查的最大绝对 logit 误差为 0，贪心 token 和所有层的 KV 均一致。共记录 75 次实际 KV 迁移，已记录的解码阶段未超预算。预算变化由实验预先指定。

### 测量范围

- 单张 RTX 3080 Ti Laptop GPU（16 GiB），PCIe Gen4 ×8，WSL2 Ubuntu 22.04。PyTorch 分配器上限为 12 GiB。表中预算指模型加载后的活跃显存增量，包含解码工作区。
- 使用真实 LongBench 文档和 PG-19 长文本，权重为 bitsandbytes NF4 双重量化，KV 为 FP16，注意力后端为 PyTorch SDPA。校准与评估文档分离。
- 从真实预填充快照恢复后计时，排除预填充和恢复。首个 token 来自快照 logits，生成 N 个 token 计时 N−1 次前向。TPOT 按每轮先求步均值再取轮次中位数，batch 2 报告整个 batch 的单步延迟。
- 固定槽位扫描共 498 条记录，匹配后保留 324 条，其中独立计时 216 条、Nsight 轨迹 108 条。完整轮次要求六个配置的采样核心和显存频率均为 810 MHz，链路为 Gen4 ×8。未锁频，结果限于单卡低频运行条件。轨迹分解使用配对均值，不能与无分析器的中位数直接相减。

[固定配置汇总](docs/figures/matched.csv) · [配对比较](docs/figures/paired.csv) · [预算与消融汇总](docs/figures/summary.csv) · [切换正确性](docs/figures/correctness.csv)

## 开发与维护

项目使用 Python 3.11 和可编辑安装。运行命令时位于项目根目录，实验数据、日志及模型不纳入 Git。已有环境可用以下命令查看依赖状态和解析配置，均不加载模型。

```bash
source .venv/bin/activate
jointkv doctor
jointkv validate --config configs/benchmark.yaml --model qwen7b
jointkv run --help
```

- `cache/` 和 `policy.py` 管理层布局、预取距离与迁移成本。`runtime/` 执行模型前向与计时，`integration/` 保留 Transformers 补丁。
- `benchmark/` 管理候选配置、单次执行和结果写入。`experiments/` 保留实验入口，`workflows/` 负责编排、预算和进程管理。
- `profiling/` 采集和解析 GPU 事件，`analysis/` 生成统计与图表。

命令行参数优先于 YAML。使用 `jointkv run --config configs/benchmark.yaml --run-dir results/my-run` 会启动真实模型推理，并在新目录写入 `measurements.jsonl` 和 `manifest.json`。已有同名目录时会停止，避免混入旧结果。

[GitHub Actions](.github/workflows/ci.yml) 在推送与合并请求时检查代码、Shell 语法及 CLI 配置。手动触发并选择 `cpu_tests` 才会执行 CPU 单元和集成测试。CI 不运行 GPU 实验或依赖本地 Nsight 轨迹的回归测试。

## Reproduction

以下命令在 WSL2 / Linux 的 Bash 中执行，从仓库根目录开始。已有环境可以跳过安装。图表和精简 CSV 已保存在 `docs/figures/`，浏览结果无需下载模型。

### 1. 安装环境

需要 NVIDIA 驱动、Git 和 uv。以下为新副本的安装步骤，使用项目固定的 Transformers 提交及依赖版本。

```bash
uv venv --python 3.11.15 .venv
source .venv/bin/activate
mkdir -p vendor results logs profiling
git clone --depth 1 --branch v4.57.3 https://github.com/huggingface/transformers.git vendor/transformers
git -C vendor/transformers rev-parse HEAD
# 预期 47b0e478f324b54f177ea7998a0791870fdd0324
uv pip install -r requirements.lock \
  --extra-index-url https://download.pytorch.org/whl/cu124 \
  --index-strategy unsafe-best-match
uv pip install --no-deps -e .
python -m jointkv.integration.patch_transformers
jointkv doctor
```

### 2. 路径 A · 从本机已有记录重建图表

需要本机的原始 JSONL、GPU 遥测和 Nsight SQLite 文件。下面在独立目录中通过符号链接读取原始输入，重建固定预算分析，输出写到新目录。仅有仓库中的汇总 CSV 时，请直接查看上方图表。

```bash
source .venv/bin/activate
repo="$PWD"
replay=$(mktemp -d "$repo/rd11-replay.XXXXXX")
mkdir -p "$replay/results/rd11"
ln -s "$repo"/results/rd11/{*.jsonl,*.sqlite,*-gpu.csv} "$replay/results/rd11/"
(cd "$replay" && jointkv analyze rd11)
echo "$replay/results/rd11/REPORT.md"
```

### 3. 路径 B · 从真实模型重新采集

以下步骤用于全新实验副本。模型版本见 [model-revisions.json](configs/model-revisions.json)。数据准备脚本会解析下载时的数据集版本，原实验 LongBench revision 为 `5e628be450b7e67fb7ae6e201bd6d8f7056f7672`。严格复用同一批输入时应保留原始 `datasets/`，跳过数据准备命令。

```bash
source .venv/bin/activate
python -m jointkv.data.download --model unsloth/Qwen2.5-14B-Instruct-bnb-4bit
python -m jointkv.data.download --model unsloth/Qwen2.5-7B-Instruct-bnb-4bit
python -m jointkv.data.download --model unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit
python -m jointkv.data.prepare_data
# 16K 扩展实验需要 PG-19
python -m jointkv.data.prepare_extra_data
bash scripts/install_nsight.sh
```

**固定槽位扫描**　下面为本次采集新建一个目录，复用模型和数据。请在同一 Bash 会话中继续执行。14B 先准备预填充快照，7B 和 8B 在扫描时自行预填充。`jointkv profile rd11` 默认采集上表五组负载，参数见 [allocation.yaml](configs/allocation.yaml)。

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

`results/rd11/trials.csv` 包含本次采集的计时和轨迹指标。完整报告使用原机的 810 MHz、PCIe Gen4 ×8 筛选条件，并包含原实验的固定说明文字。新机器可能没有匹配轮次。分析新数据时请以新 CSV 为准，不要把历史报告文字当作新测量。原实验还包含额外重复和中断恢复轮次，默认扫描不会自动产生完全相同的 498 条记录。

**14B 预算、消融与动态切换**　继续在 `$work` 下执行。四个参数依次为输入长度、batch、输出 token 数和正式重复次数。以下命令复现 8K 单请求的短生成和长生成对照。分析脚本需要同步采集的 GPU 遥测，并按美国东部时间解析时间戳。扩展实验会追加记录，重复运行时应使用新的工作目录。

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

**完整扩展矩阵**　如果要运行 12 组负载，可在新的工作目录用下列命令替代上面的两组 8K 对照。驱动自动采集遥测，参数 `8` 为时间预算（小时），到时可能只完成部分负载。结果见 `results/extension/summary.csv`、`migration.csv` 和 `correctness.csv`。

```bash
cd "$repo"
full=$(mktemp -d "$repo/jointkv-full.XXXXXX")
ln -s "$repo"/{models,datasets,configs,tools} "$full/"
cd "$full"
mkdir -p results logs
TZ=America/New_York python -m jointkv.workflows.run_extension 8
jointkv analyze extension
```
