def main():
    import json
    from pathlib import Path

    import matplotlib
    import numpy as np
    import pandas as pd

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from jointkv.profiling.telemetry import interval_state

    root = Path("results/extension")

    def read(p):
        if p.exists():
            for line in p.read_text().splitlines():
                if line.endswith("}"):
                    yield json.loads(line)

    def telemetry():
        d = pd.concat(
            [
                pd.read_csv(root / f, skipinitialspace=True)
                for f in ["gpu.csv", "resume.csv"]
                if (root / f).exists()
            ],
            ignore_index=True,
        )
        d["utc"] = (
            pd.to_datetime(d.timestamp, errors="coerce")
            .dt.tz_localize("America/New_York")
            .dt.tz_convert("UTC")
        )
        for i, k in [(4, "util"), (7, "core_mhz"), (8, "memory_mhz")]:
            d[k] = pd.to_numeric(d.iloc[:, i].str.extract(r"(\d+)")[0], errors="coerce")
        return d

    gpu = telemetry()
    raw = []
    checks = []
    coverage = []
    moves = []
    skips = []
    for d in sorted(root.glob("*-*-*")):
        if not d.is_dir():
            continue
        c, b, n = map(int, d.name.split("-"))
        key = dict(context=c, batch=b, output=n)
        for r in read(d / "verify.jsonl"):
            checks.append(
                dict(
                    **key,
                    reference=r["reference"],
                    max_abs=r["max_abs"],
                    mean_abs=r["mean_abs"],
                    kv=r["kv_equal"],
                    tokens=r["tokens_equal"],
                    steps=len(r["moves"]),
                )
            )
        for r in read(d / "skip.jsonl"):
            skips.append(dict(**key, **r))
        trials = [r for r in read(d / "eval.jsonl") if r["repeat"] >= 0]
        refs = {
            r["repeat"]: r["output_ids"]
            for r in trials
            if r["method"] == "hf" and "output_ids" in r
        }
        caldocs = {doc for r in read(d / "cal.jsonl") for doc in r.get("document_ids", [])}
        testdocs = {doc for r in trials for doc in r.get("document_ids", [])}
        assert not caldocs & testdocs
        coverage.append(
            dict(
                **key,
                finished=(d / "done").exists(),
                trials=len(trials),
                hf_refs=len(refs),
                errors=sum(r["status"] != "ok" for r in trials),
                cal_docs=len(caldocs),
                test_docs=len(testdocs),
            )
        )
        for r in trials:
            if "output_ids" not in r:
                continue
            ref = refs.get(r["repeat"])
            ok = ref == r["output_ids"] if ref else None
            cfg = r["configuration"]
            hw = interval_state(gpu, r["decode_started_utc"], r["decode_finished_utc"], 0)
            for move in r["moves"]:
                moves.append(dict(**key, rep=r["repeat"], **move, phases=r.get("phases")))
            labels = (
                r["labels"]
                if r["method"] != "hf"
                else [("HF", B) for B in [256, 512, 1024, 2048, 4096]]
            )
            for label, B in labels:
                status = r["status"] if r["peak_delta_mib"] <= B else "over_budget"
                raw.append(
                    dict(
                        **key,
                        method=label,
                        budget=B,
                        rep=r["repeat"],
                        resumed=r.get("resumed", False),
                        R=round(cfg["ratio"] * 48),
                        D=cfg["distance"],
                        P=cfg["placement"],
                        status=status,
                        match=ok,
                        clock=hw["hardware_regime"],
                        tpot=r["tpot_ms"],
                        throughput=r["decode_tokens_s"],
                        peak=r["peak_delta_mib"],
                        reserved=r["peak_reserved_mib"],
                        migration=sum(x["migration_ms"] for x in r["moves"]),
                        h2d=r["decode_h2d_bytes"] / 2**20 / (n - 1),
                        d2h=r["decode_d2h_bytes"] / 2**20 / (n - 1),
                    )
                )
    for name, values in [
        ("coverage", coverage),
        ("correctness", checks),
        ("migration", moves),
        ("skips", skips),
        ("trials", raw),
    ]:
        pd.DataFrame(values).to_csv(root / (name + ".csv"), index=False)
    if not raw:
        quit()
    df = pd.DataFrame(raw)
    ok = df[(df.status == "ok") & df.match.eq(True)]
    groups = ["context", "batch", "output", "budget", "method", "R", "D", "P"]
    summary = []
    rng = np.random.default_rng(2026)
    for keys, g in ok.groupby(groups):
        ci = np.percentile(np.median(rng.choice(g.tpot, (10000, len(g))), axis=1), [2.5, 97.5])
        summary.append(
            dict(
                zip(groups, keys),
                n=len(g),
                ms=g.tpot.median(),
                ci_low=ci[0],
                ci_high=ci[1],
                tokens_s=g.throughput.median(),
                peak=g.peak.max(),
                reserved=g.reserved.max(),
                migration=g.migration.median(),
                h2d=g.h2d.median(),
                d2h=g.d2h.median(),
                clocks=",".join(sorted(set(g.clock))),
            )
        )
    s = pd.DataFrame(summary)
    s.to_csv(root / "summary.csv", index=False)
    print(coverage)
    if s.empty:
        quit()
    print(
        s[(s.method == "JointKV") & (s.n == 5)][
            ["context", "batch", "output", "budget", "R", "D", "ms"]
        ]
        .round(1)
        .to_string(index=False)
    )

    lines = [
        "# JointKV 14B 扩展实验",
        "",
        "Qwen2.5-14B-Instruct NF4，FP16 KV，SDPA，单卡 12 GiB PyTorch 分配器上限。表内预算是模型载入后的 allocated 峰值增量，含解码工作区。全部为真实文本预填充快照恢复后的独立解码，耗时不含恢复与预填充。",
        "",
        "## 结果范围",
        "",
        f"已结束 {sum(x['finished'] for x in coverage)} 组，记录 {sum(x['trials'] for x in coverage)} 次正式运行。每组目标为随机顺序的 5 次新缓存重复，同一组复用同一批文档。每个配置先做短预热。硬件频率波动，所有延迟均为描述性统计，不据此推断受控加速。",
        "",
        "短测 8 个输出对应 7 次解码，长测 128 个输出对应 127 次解码。时间单位均为 ms/token。HF 和不受预算改变影响的固定配置允许跨档复用，原始 eval.jsonl 每行代表一次物理运行。每档先按实际增量重新判定可行性。只有与同轮 HF 序列一致、预算内且五次齐全才列中位数。空白包括没有合法候选、超限或缺少有效重复，详见 skips.csv、coverage.csv、trials.csv 和各目录日志。",
        "",
        "## 数值与切换检查",
        "",
        "每个负载在正式测量前按给定 token 执行 6 输出检查，依次收紧预算、更换层数和位置并恢复预算。比较各步 logits、贪心输出和最终 48 层全部 K/V 的 SHA256。表中重复运行同一检查也保留在 correctness.csv。",
        "",
        f"有 {len(checks)} 条检查记录，最大绝对误差 {max(x['max_abs'] for x in checks)}，完整 KV 与 token 全部一致为 {all(x['kv'] and x['tokens'] for x in checks)}。参考为恢复后的全 GPU 或 D=0 全卸载，具体见 correctness.csv。未独立验证每个快照自身的 prefill。",
        "",
        "## 预算对照",
        "",
        "| 输入 | batch | 输出 | 预算 MiB | HF | 固定常驻＋预取 | JointKV | R/D/P | 峰值增量 MiB |",
        "|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]

    def value(g, method, col="ms"):
        x = g[g.method == method]
        return f"{x.iloc[0][col]:.1f}" if len(x) == 1 else "—"

    complete = s[s.n == 5]
    for key, g in complete.groupby(groups[:4]):
        if key[2] == 128 and key[3] != (512 if key[1] == 1 else 1024):
            continue
        j = g[g.method == "JointKV"]
        config = "—" if not len(j) else "/".join(str(j.iloc[0][f]) for f in ["R", "D", "P"])
        lines.append(
            "| "
            + " | ".join(
                map(
                    str,
                    [
                        *key,
                        value(g, "HF"),
                        value(g, "fixed"),
                        value(g, "JointKV"),
                        config,
                        value(g, "JointKV", "peak"),
                    ],
                )
            )
            + " |"
        )
    lines += [
        "",
        "## 消融与动态切换",
        "",
        "R 在均匀分布下仅校准常驻数量，D 为全卸载的自适应预取，RD 限定均匀分布，RDP 允许四种位置。部分候选的 R 不同，位置贡献应另看固定 R/D 的 8K 试验。动态策略从两倍表中预算开始，在约三分之一处收紧至表中预算，再恢复至两倍。每次按校准时测得的迁移带宽和剩余步数摊销成本，恢复预算时可保留原配置。动态列包含决策和迁移时间，比较对象是始终满足最低预算的 RDP。预算变化由实验给定，未注入模拟计算或额外显存占用。",
        "",
        "| 输入 | batch | 输出 | 低预算 MiB | R | D | RD | RDP | 动态 | 每请求迁移 ms |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, g in complete.groupby(groups[:3]):
        c, b, n = key
        B = 1024 if b > 1 or c >= 16384 else 512
        f = g[g.budget == B]
        lines.append(
            "| "
            + " | ".join(
                map(
                    str,
                    [
                        *key,
                        B,
                        *[value(f, x) for x in ["R", "D", "RD", "JointKV"]],
                        value(g, "moving"),
                        value(g, "moving", "migration"),
                    ],
                )
            )
            + " |"
        )
    lines += [
        "",
        "4K batch 2 长测经历环境重启，前五条记录来自重启前。恢复时复用校准表、迁移带宽和同一份快照，重新预热。trials.csv 的 resumed 字段区分阶段。汇总仅用于描述，不能作为受控跨阶段比较。",
        "",
        "## 8K 层位置对照",
        "",
        "固定 R=10、D=1，512 MiB，batch 1，8 个输出。均匀位置与固定组合共用一次物理运行。",
        "",
    ]
    for row in complete[
        (complete.context == 8192)
        & (complete.batch == 1)
        & (complete.output == 8)
        & complete.method.isin(["uniform", "back", "grouped", "front"])
    ].itertuples():
        lines.append(
            f"- {row.method} 为 {row.ms:.1f} ms/token，95% 区间 [{row.ci_low:.1f}, {row.ci_high:.1f}]。"
        )
    lines += [
        "",
        "区间重叠且硬件频率波动。这里不能确定某种位置普遍更快。全常驻时记录的 D 不产生实际预取。没有动态列的组可能因两档选择相同而跳过。",
        "",
        "![短测吞吐](budget.png)",
        "",
        "## 限制与复核",
        "",
        "4K/batch 1/8 输出只记录请求整体峰值。后续动态组还记录各阶段峰值，切换瞬间允许按较高预算释放旧层。迁移日志包含新旧常驻集合、实际传输字节数、决策与执行时间。配置相同的预算不代表独立策略。校准使用独立文本，每个候选两次 5 输出测量，短校准对长生成的预测有不确定性。原始样本的频率标签来自每秒遥测，短区间可能没有采样点。",
        "",
        "summary.csv 给出中位数、重复运行 bootstrap 95% 区间、解码吞吐、每步通信 MiB 和峰值。migration.csv、correctness.csv、gpu.csv 分别保存切换、数值和硬件记录。",
    ]
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")
    j = complete[(complete.method == "JointKV") & (complete.output == 8)]
    if len(j):
        fig, ax = plt.subplots(figsize=(9, 5))
        for (c, b), g in j.groupby(["context", "batch"]):
            ax.plot(g.budget, g.tokens_s, "o-", label=f"{c // 1024}K / B{b}")
        ax.set_xscale("log", base=2)
        ax.set_xticks([256, 512, 1024, 2048, 4096], ["256", "512", "1024", "2048", "4096"])
        ax.set(
            xlabel="Active memory budget (MiB)",
            ylabel="Batch output tokens/s",
            title="14B NF4 | 7 decode steps | 5 repeats | variable clocks",
        )
        ax.legend(ncol=3, fontsize=8)
        fig.tight_layout()
        fig.savefig(root / "budget.png", dpi=160)

    audit = []
    for folder in sorted(root.glob("*-*-*")):
        if not folder.is_dir():
            continue
        rows = [x for x in read(folder / "eval.jsonl") if x["repeat"] >= 0]
        hf = {x["repeat"]: x["output_ids"] for x in rows if x["method"] == "hf"}
        keys = [(x["repeat"], str(x["labels"])) for x in rows]
        assert len(set(keys)) == len(rows)
        audit.append(
            dict(
                case=folder.name,
                physical_trials=len(rows),
                match=sum(
                    x.get("output_ids") == hf.get(x["repeat"]) for x in rows if x["repeat"] in hf
                ),
                ok=sum(x["status"] == "ok" for x in rows),
                moves=sum(bool(mv["h2d"] + mv["d2h"]) for x in rows for mv in x["moves"]),
                phase_failures=sum(
                    peak > limit for x in rows for limit, peak, _ in x.get("phases", [])
                ),
            )
        )
    pd.DataFrame(audit).to_csv(root / "audit.csv", index=False)
    stage = ok[
        (ok.context == 4096)
        & (ok.batch == 2)
        & (ok.output == 128)
        & (ok.method.isin(["HF", "fixed", "JointKV", "moving"]))
        & ((ok.budget == 1024) | ((ok.method == "moving") & (ok.budget == 2048)))
    ]
    table = stage.groupby(["method", "resumed"]).tpot.agg(["count", "median"]).reset_index()
    table.to_csv(root / "restart.csv", index=False)
    lines += [
        "",
        "## 重启分组与审计",
        "",
        "4K、batch 2、128 输出，固定预算为 1024 MiB，动态预算为 2048 → 1024 → 2048 MiB。",
        "",
        "| 方法 | 阶段 | 次数 | 中位延迟 ms/token |",
        "|---|---|---:|---:|",
    ]
    for x in table.itertuples():
        lines.append(
            f"| {x.method} | {'恢复后' if x.resumed else '重启前'} | {x.count} | {x.median:.1f} |"
        )
    lines += [
        "",
        f"去除预热和预算复用后，共 {sum(x['physical_trials'] for x in audit)} 条正式测量，{sum(x['match'] for x in audit)} 条与同轮 HF 序列一致（含参考本身）。实际搬移 KV 的切换共 {sum(x['moves'] for x in audit)} 次。已记录阶段中超预算 {sum(x['phase_failures'] for x in audit)} 次。各组见 audit.csv。",
        "",
        "未执行 8K×4、16K×2/4 的扩展计时，未完成全部长生成矩阵和跨模型复验。14B 长生成只覆盖 4K×1/2 与 8K×1 的重点预算。预算压力来自预定事件，尚未评估外部显存竞争下的自动触发。",
    ]
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(table)


if __name__ == "__main__":
    main()
