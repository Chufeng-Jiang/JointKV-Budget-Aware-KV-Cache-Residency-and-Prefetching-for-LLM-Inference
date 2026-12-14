"""Build an evidence-only report from selected raw evaluation files."""


def main():
    import glob
    import json
    from pathlib import Path

    import pandas as pd

    def rows(path):
        return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]

    lines = [
        "# JointKV 实验记录",
        "",
        "本报告由真实测量生成。已完成的是有限预算下的研究原型与紧凑评估，不是研究计划中的完整论文实验。",
        "",
        "## 核心结果",
        "",
        "14B NF4、8K 输入、batch=1、512 MiB 活跃 KV+workspace 增量预算、32 输出、五次重复的独立解码测量：HF 1213.7 ms/token，固定常驻+预取 990.6 ms/token，JointKV 938.7 ms/token。JointKV 吞吐分别提高约 29.3% 和 5.5%；与固定组合的实测显存峰值相同。此处不含 prefill 和 KV 恢复时间。",
        "",
        "![主实验](summary/14b-main-comparison.png)",
        "",
        "主实验来自遥测所见的 810 MHz 显存低频阶段，不能直接外推到正常高频性能。后期混合频率记录另存为描述性结果。完整实验矩阵和请求内 R/P 迁移尚未完成。",
        "",
        "## 环境与实验口径",
        "",
        "- RTX 3080 Ti Laptop GPU 16 GiB；WSL2 Ubuntu 22.04；i7-12700H；WSL RAM 约 23.5 GiB。",
        "- 三个社区 NF4 double-quantization 4-bit checkpoint；不是整数 INT4。FP16 compute/KV，SDPA，所有权重常驻 GPU。",
        "- PyTorch 2.6.0+cu124；Transformers 4.57.3 源码修改。版本、模型 revision、源码 SHA 及补丁随项目保存。",
        "- 首阶段 GPU 出现 SW Thermal Slowdown，用户确认已接电并要求按当前设置继续。绝对性能只代表该状态；遥测见 gpu-telemetry*.csv。",
        "- CUDA allocator 总上限 12 GiB；实验预算约束相对加载后模型的活跃 allocated 增量（KV 加额外 workspace），不等于 reserved 或整卡物理占用。",
        "- 校准与测试文档按内容 hash 分离。每个测试工作负载使用同一真实文本、同一 token 序列，目标五次 fresh-cache 重复；这些重复不是五个独立文档。",
        "- decode_only_restored_real_kv：从真实 HF prefill 恢复完整 KV，再执行所有真实模型 decode 层；恢复成本不计入 decode，TTFT 为 null。end_to_end 则包含逐请求 512-token chunked prefill。",
        "- R/P 从独立校准表选择并在请求内固定；D 在 token 边界用 EWMA 调整，校准 D 为下限。未实现请求中途 R/P 迁移。",
        "",
        "## 正确性",
        "",
        "| 检查文件 | context / batch | 通过数 | 最大 logits 绝对误差 | 完整 KV 一致 |",
        "|---|---|---:|---:|---|",
    ]
    coverage = Path("results/summary/all_rows.csv")
    if coverage.exists():
        rawcoverage = pd.read_csv(coverage)
        good = rawcoverage[rawcoverage.status == "ok"]
        cover = [
            "## 已执行性能工作负载",
            "",
            "| 模型 | context | batch | 输出 | 数据 / 口径 | 成功记录（含质量排除） | 质量排除数 |",
            "|---|---:|---:|---:|---|---:|---:|",
        ]
        for keys, g in good.groupby(
            ["model", "context", "batch", "output_length", "dataset", "measurement_scope"]
        ):
            dropped = g.quality_exclusion.fillna("").ne("").sum() if "quality_exclusion" in g else 0
            cover.append(
                f"| {Path(keys[0]).name} | {keys[1]} | {keys[2]} | {int(keys[3])} | {Path(keys[4]).stem} / {keys[5]} | {len(g)} | {dropped} |"
            )
        insertion = lines.index("## 正确性")
        lines[insertion:insertion] = cover + [""]
    for file in sorted(glob.glob("results/correctness-*.jsonl")):
        rs = rows(file)
        sizes = sorted({(r.get("context", 128), r.get("batch", 1)) for r in rs})
        lines.append(
            f"| {Path(file).name} | {sizes} | {sum(r.get('passed', False) for r in rs)}/{len(rs)} | {max((r.get('max_abs_logit_error', float('inf')) for r in rs), default=0)} | {all(r.get('kv_cache_exact_equal', False) for r in rs)} |"
        )
    agreement = Path("results/output-agreement.json")
    if agreement.exists():
        ar = json.loads(agreement.read_text())
        lines += [
            "",
            f"性能运行生成序列：{sum(len(r['comparisons']) for r in ar)} 条记录，全部匹配参考：{all(r['all_match'] for r in ar)}。详细分组见 output-agreement.json。生成 token 一致不替代完整 logits/KV 检查。",
        ]
    smoke = Path("results/generate-api.json")
    if smoke.exists():
        lines += ["", "model.generate API 检查：" + smoke.read_text().strip()]
    agg = Path("results/summary/aggregates.csv")
    df = pd.read_csv(agg) if agg.exists() and agg.stat().st_size > 5 else pd.DataFrame()
    if len(df):
        lines += [
            "",
            "## 性能结果",
            "",
            "TPOT 为逐 token 同步的平均延迟，再取重复运行中位数；包含在线控制开销。吞吐量按 batch / TPOT 计算。32 输出包含 31 次 decode forward，128 输出包含 127 次。bootstrap 95% CI 仅描述本次重复运行。",
            "",
            "| 模型 / context / batch / 输出 / 数据 / 口径 / 频率组 | 预算 MiB | 方法 | n | TPOT 中位数 ms | 95% CI ms | tokens/s | allocated / reserved 峰值 MiB |",
            "|---|---:|---|---:|---:|---|---:|---:|",
        ]
        for _, r in df.iterrows():
            scope = (
                "decode-only"
                if r.measurement_scope == "decode_only_restored_real_kv"
                else r.measurement_scope
            )
            lines.append(
                f"| {Path(r.model).name} / {r.context} / {r.batch} / {r.output_length} / {Path(r.dataset).stem} / {scope} / {r.hardware_regime} | {r.kv_budget_mib} | {r.method} | {r.n} | {r.median_tpot_ms:.2f} | [{r.ci95_low:.2f}, {r.ci95_high:.2f}] | {r.median_tokens_s:.3f} | {r.peak_allocated_mib:.1f} / {r.peak_reserved_mib:.1f} |"
            )
        lines += [
            "",
            "少于五次的组属于不完整测量。严格串行 serial 为补充顺序测量，未与主实验各方法随机交错。原 sync 标签是 D=0 按需读取，仍使用复制 stream。",
            "",
            "### 相对 HF 的吞吐量",
            "",
            "| 模型 / context / batch / 输出 / 数据 / 口径 / 频率组 | 预算 MiB | JointKV / HF |",
            "|---|---:|---:|",
        ]
        for keys, g in df.groupby(
            [
                "model",
                "context",
                "batch",
                "dataset",
                "kv_budget_mib",
                "output_length",
                "measurement_scope",
                "hardware_regime",
            ]
        ):
            hf = g[g.method == "hf"]
            ours = g[g.method == "jointkv"]
            if len(hf) == 1 and len(ours) == 1 and hf.iloc[0].n >= 5 and ours.iloc[0].n >= 5:
                speed = ours.iloc[0].median_tokens_s / hf.iloc[0].median_tokens_s
                lines.append(
                    f"| {Path(keys[0]).name} / {keys[1]} / {keys[2]} / {keys[5]} / {Path(keys[3]).stem} / {keys[6]} / {keys[7]} | {keys[4]} | {speed:.3f}× |"
                )
        lines += [
            "",
            "## 主要发现与解释边界",
            "",
            "14B / 8K / batch 1 / 512 MiB / 32 输出：独立校准选择 R=9、D=2、uniform。相对固定组合 R=10、D=1，实际 allocated 峰值均约 9921 MiB、reserved 均为 10464 MiB；约 5.5% 吞吐收益支持这一工作负载下的联合分配价值。相对 HF 约 29.3% 吞吐收益是在相同预算下取得，HF 实际占用更少，不能称为相同实际显存比较。",
            "",
            "自适应预取单独使用时与固定 D=2 的区间重叠，本轮未证明额外收益。稳定低频主实验 D 历史保持在校准距离；不能把全部收益归因于在线动态调整。层分布目前主要来自两次校准测量，不能据此宣称稳定的分布优化收益。",
            "",
            "7B/8B 的 2K、512 MiB 场景可容纳完整 KV，JointKV 选择完整常驻并接近 GPU resident；此处主要收益来自避免不必要的卸载。HF 与自定义管理器还存在 CPU buffer 分配/复用和恢复路径等实现差异，应以共享管理器的消融解释机制贡献。",
        ]
    if coverage.exists():
        entire = rawcoverage[
            (rawcoverage.status == "ok") & (rawcoverage.measurement_scope == "end_to_end")
        ]
        if len(entire) and "generation_wall_ms" in entire:
            lines += [
                "",
                "## 完整 prefill + 生成计时（描述性）",
                "",
                "模型已加载，输入已 tokenize；计时包含 chunked prefill、逐步生成与 CPU token 收集。以下表格保留全部成功运行，包括硬件波动记录，因此不据此宣称受控加速比。",
                "",
                "| 模型 / context / batch | 方法 | n | TTFT 中位数 ms | 生成请求 wall 中位数 ms |",
                "|---|---|---:|---:|---:|",
            ]
            for keys, g in entire.groupby(["model", "context", "batch", "method"]):
                lines.append(
                    f"| {Path(keys[0]).name} / {keys[1]} / {keys[2]} | {keys[3]} | {len(g)} | {g.ttft_ms.median():.2f} | {g.generation_wall_ms.median():.2f} |"
                )
    events = Path("results/pilot-events.jsonl")
    if events.exists():
        starts = {}
        calcost = []
        for r in rows(events):
            job = r.get("job", "")
            if r.get("status") == "started":
                starts[job] = r["elapsed_s"]
            if r.get("status") == "finished" and "calibration" in job and job in starts:
                calcost.append((job, r["elapsed_s"] - starts[job]))
        lines += [
            "",
            "## 校准成本",
            "",
            "校准为离线工作，未计入测试 TPOT。以下为 driver 记录的实际总耗时，包括模型加载、真实 prefill、warmup 和候选计时：",
        ]
        lines += [f"- {name}: {seconds:.1f} 秒。" for name, seconds in calcost]
        lines += [
            "",
            "14B/8K 校准约 436 秒。若把这次全部冷启动校准成本摊入，按主实验相对 HF 每步节省约 0.275 秒粗算，需要约 1,585 个 decode steps；相对固定组合每步约 0.052 秒，则约 8,400 步。该算术只说明一次性搜索成本需多请求复用，不能当作端到端实测收益。未见工作负载当前会拒绝选择，不能直接泛化到新 context/batch。",
        ]
    raw = Path("results/summary/all_rows.csv")
    if raw.exists():
        rawdf = pd.read_csv(raw)
        counts = rawdf.status.value_counts().to_dict() if "status" in rawdf else {}
        lines += [
            "",
            "## 失败与可行性",
            "",
            f"汇总输入中的状态计数：{counts}。",
            "硬件质量排除规则另见 exclusions.json；被排除的测量仍在 all_rows.csv 和原始 JSONL，未进入受控比较聚合。其原始分组的描述性中位数/范围另见 exploratory_aggregates.csv，不将其解释为受控加速比。",
            "",
            "infeasible 表示预算预检查拒绝，不能称作实际 CUDA OOM。所有预算超限、OOM、错误都保留，不以速度零替代。",
        ]
    probe = Path("results/long-context-isolated.jsonl")
    if not probe.exists():
        probe = Path("results/long-context-feasibility.jsonl")
    if probe.exists():
        lines += ["", "长上下文真实 PG-19 可行性探测（单次，不是重复性能评估）："]
        for r in rows(probe):
            lines.append(
                f"- context={r['context']}, {r['method']}: {r['status']}；allocator 上限 {r.get('total_allocator_budget_mib', 12288)} MiB，allocated 峰值 {r.get('peak_allocated_mib', 0):.1f} MiB；参考 logits/token/完整 KV 检查：{r.get('correctness_passed', '未获得独立参考' if r['method'] == 'partial_feasibility' else '参考/基线')}。"
            )
        lines += [
            "",
            "初版同进程探测记录保留在 long-context-feasibility.jsonl；若存在 long-context-isolated.jsonl，本节优先使用每方法独立进程复核，避免前一轮 OOM 污染。可行性比较使用统一 12 GiB allocator 上限；若出现 gpu_reference，它仅为正确性验证提供 14 GiB GPU 常驻参考，不参与 12 GiB 可行性/性能比较。部分常驻配置为手工可行性配置，不能称为校准后最优策略。没有独立参考的 32K 成功运行只证明该次生成可行，不能据此宣称其长上下文数值正确性已验证。",
        ]
    audit = Path("results/calibration-hardware-audit.json")
    if audit.exists():
        bad = [r["file"] for r in json.loads(audit.read_text()) if r["inconsistent_clock_regimes"]]
        lines += [
            "",
            "## 硬件状态审计",
            "",
            "优先按实际 decode 时间区间匹配 1–5 秒遥测；旧记录使用 trial 区间的高利用率采样点。采样不能证明期间始终恒频；unobserved 不代表稳定。不同频率组不混合聚合。当前发现校准时频率切换的文件："
            + str(bad),
            "",
            "2026-12-12 05:08–05:10 EST 附近出现 810→5001→810 MHz 切换。该时间段校准和 profiling 不能直接用于受控性能比较；原始记录保留，必要重测另存新文件。",
        ]
    profile = Path("profiling/overlap-summary.json")
    if profile.exists():
        lines += [
            "",
            "## Nsight",
            "",
            "实际 CUDA 拷贝/内核统计及时间区间重叠见 ../profiling/overlap-summary.json 与 timeline.png；这是带 instrumentation 的独立观测，不能替代主实验计时。若图中标记 CLOCK MISMATCH，则这些不同运行的重叠率不能进行受控横向比较。",
        ]
    lines += [
        "",
        "## 执行中断与恢复",
        "",
        "原 GPU 进程在环境中断后已不存在；旧遥测止于 2026-12-12 05:50:09 EST。此前正式运行约 2 小时 18 分。恢复阶段另设最多 40 分钟，优先完成长上下文正确性/可行性与剩余数据集，停机时间不计入活跃运行额度。batch=2 原性能批次仅落盘部分重复，不补成或伪称五次完整重复。详情见 recovery-finish-events.jsonl 和 final-check-events.jsonl；恢复阶段于 12:03:45 EST 完成，约 32 分 50 秒，未用满 40 分钟上限。",
    ]
    lines += [
        "",
        "## 尚未完成的范围",
        "",
        "完整 context×batch×budget 矩阵、混合长度 batch、更多独立请求、在线 R/P 迁移与切换摊销、跨工作负载鲁棒性、完整层分布留出测试和论文级统计均未完成。128 输出、batch 2、多数据集与 32K 探测是否运行，以本报告表格及 supplement-events.jsonl 为准；未出现的组合没有结论。",
        "",
        "## 复现与审查",
        "",
        "- ../README.md：环境、机制、预算、限制与命令。",
        "- summary/all_rows.csv、summary/aggregates.csv：原始性能记录合集和聚合。",
        "- pilot-events.jsonl、supplement-events.jsonl：执行、失败与预算跳过记录。",
        "- transformers.patch、code-manifest.json、source-snapshot.zip：源码差异和可复现快照。",
        "- ../configs/model-revisions.json、environment.json：固定模型与软件版本。",
        "",
        "相关工作已包含部分驻留和异步预取；本实现不声称首次提出这些机制。当前结果是进一步研究的证据，不足以直接声称完成一篇可发表论文。",
    ]
    Path("results/REPORT.md").write_text("\n".join(lines) + "\n")
    print("Wrote results/REPORT.md")


if __name__ == "__main__":
    main()
