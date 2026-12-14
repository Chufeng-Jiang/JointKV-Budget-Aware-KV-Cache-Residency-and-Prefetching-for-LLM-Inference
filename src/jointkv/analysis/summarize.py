def main():
    import argparse
    import json
    from pathlib import Path

    import matplotlib
    import numpy as np
    import pandas as pd

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--out", default="results/summary")
    a = p.parse_args()
    records = [
        dict(json.loads(line), source_file=file)
        for file in a.files
        for line in Path(file).read_text().splitlines()
    ]
    excluded = (
        json.loads(Path("results/exclusions.json").read_text())
        if Path("results/exclusions.json").exists()
        else {}
    )
    for r in records:
        r["quality_exclusion"] = excluded.get(r["source_file"], "")
    from jointkv.profiling.telemetry import annotate

    records = annotate(records)
    for r in records:
        if r["hardware_regime"] == "mixed_memory_clocks":
            r["quality_exclusion"] = (
                r["quality_exclusion"] + "; Mixed memory-clock regimes within the recorded interval"
            ).strip("; ")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out / "all_rows.csv", index=False)

    def median_optional(rs, key):
        values = [r[key] for r in rs if r.get(key) is not None]
        return float(np.median(values)) if values else None

    exploratory = []
    explore_groups = {}
    for r in records:
        if r.get("status") == "ok" and "tpot_ms" in r:
            k = (r["source_file"], r["method"], json.dumps(r["configuration"], sort_keys=True))
            explore_groups.setdefault(k, []).append(r)
    for (source, method, cfg), rs in explore_groups.items():
        excluded_n = sum(bool(r.get("quality_exclusion")) for r in rs)
        if not excluded_n:
            continue
        vals = [r["tpot_ms"] for r in rs]
        exploratory.append(
            dict(
                source_file=source,
                method=method,
                configuration=cfg,
                n=len(rs),
                median_tpot_ms=float(np.median(vals)),
                min_tpot_ms=min(vals),
                max_tpot_ms=max(vals),
                excluded_from_controlled_n=excluded_n,
                median_ttft_ms=median_optional(rs, "ttft_ms"),
                median_generation_wall_ms=median_optional(rs, "generation_wall_ms"),
                median_end_to_end_tokens_s=median_optional(rs, "end_to_end_tokens_s"),
                observed_hardware_regimes=";".join(sorted({r["hardware_regime"] for r in rs})),
                interpretation="Descriptive only: uncontrolled hardware/calibration, not a controlled speedup estimate",
            )
        )
    pd.DataFrame(exploratory).to_csv(out / "exploratory_aggregates.csv", index=False)
    groups = {}
    for r in records:
        if (
            r.get("quality_exclusion")
            or r.get("status") != "ok"
            or r.get("split") != "test"
            or "tpot_ms" not in r
        ):
            continue
        key = (
            r["model"],
            r["context"],
            r["batch"],
            r["kv_budget_mib"],
            r["method"],
            r.get("dataset", "datasets/longbench.jsonl"),
            json.dumps(r["configuration"], sort_keys=True),
            r.get("measurement_scope", "end_to_end"),
            r["output_length"],
            r["hardware_regime"],
        )
        groups.setdefault(key, []).append(r)
    rng = np.random.default_rng(20261212)
    rows = []
    for key, rs in groups.items():
        vals = np.array([r["tpot_ms"] for r in rs])
        boots = np.median(rng.choice(vals, (10000, len(vals)), replace=True), axis=1)
        rows.append(
            dict(
                zip(
                    [
                        "model",
                        "context",
                        "batch",
                        "kv_budget_mib",
                        "method",
                        "dataset",
                        "configuration",
                        "measurement_scope",
                        "output_length",
                        "hardware_regime",
                    ],
                    key,
                ),
                median_ttft_ms=median_optional(rs, "ttft_ms"),
                median_generation_wall_ms=median_optional(rs, "generation_wall_ms"),
                median_end_to_end_tokens_s=median_optional(rs, "end_to_end_tokens_s"),
                n=len(rs),
                median_tpot_ms=float(np.median(vals)),
                ci95_low=float(np.quantile(boots, 0.025)),
                ci95_high=float(np.quantile(boots, 0.975)),
                median_tokens_s=float(np.median([r["decode_tokens_s"] for r in rs])),
                peak_allocated_mib=max(r["peak_allocated_mib"] for r in rs),
                peak_reserved_mib=max(r["peak_reserved_mib"] for r in rs),
                peak_delta_mib=max(r.get("peak_delta_mib", 0) for r in rs),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(out / "aggregates.csv", index=False)
    if len(df):
        for (model, context, batch, dataset, scope, output, hardware), sub in df.groupby(
            [
                "model",
                "context",
                "batch",
                "dataset",
                "measurement_scope",
                "output_length",
                "hardware_regime",
            ]
        ):
            fig, ax = plt.subplots(figsize=(7, 4))
            for method, part in sub.groupby("method"):
                part = part.sort_values("kv_budget_mib")
                ax.plot(part.kv_budget_mib, part.median_tokens_s, "o-", label=method)
            ax.set(
                xlabel="KV + workspace budget (MiB)",
                ylabel="Decode output tokens/s",
                title=f"{Path(model).name} / context {context} / batch {batch} / {hardware}",
            )
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(
                out
                / f"{Path(model).name}-{context}-{batch}-{Path(dataset).stem}-{scope}-out{output}-{hardware}.png",
                dpi=160,
            )
            plt.close(fig)
    print(df.to_string(index=False) if len(df) else "No completed valid test measurements")


if __name__ == "__main__":
    main()
