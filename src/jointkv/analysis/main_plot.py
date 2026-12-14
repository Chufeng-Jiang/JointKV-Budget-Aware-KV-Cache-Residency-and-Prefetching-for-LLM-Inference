def main():
    import matplotlib
    import pandas as pd

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv("results/summary/aggregates.csv")
    df = df[
        (df.model.str.contains("14B"))
        & (df.context == 8192)
        & (df.kv_budget_mib == 512)
        & (df.output_length == 32)
        & (df.dataset == "datasets/longbench.jsonl")
        & (df.measurement_scope == "decode_only_restored_real_kv")
        & (df.hardware_regime == "mem_810")
    ]
    names = {
        "hf": "Original HF offloading",
        "sync": "On-demand (D=0)",
        "fixed": "Fixed prefetch (D=2)",
        "adaptive_d": "Adaptive prefetch only",
        "residency": "Residency only (R=10)",
        "combined": "Residency + fixed (R=10,D=1)",
        "jointkv": "JointKV (R=9,D=2)",
    }
    order = list(names)
    df = df.set_index("method").reindex(order).dropna(subset=["median_tpot_ms"])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    vals = df.median_tpot_ms / 1000
    ax.barh(
        range(len(df)),
        vals,
        color=["#1c9373" if m == "jointkv" else "#7093ac" for m in df.index],
        xerr=[(df.median_tpot_ms - df.ci95_low) / 1000, (df.ci95_high - df.median_tpot_ms) / 1000],
        capsize=3,
    )
    ax.set_yticks(range(len(df)), [names[m] for m in df.index])
    ax.invert_yaxis()
    for i, v in enumerate(vals):
        ax.text(v + 0.025, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, max(vals) * 1.15)
    ax.set_xlabel("Decode seconds/token (lower is better)")
    ax.set_title("Qwen2.5-14B • 8K real context • 512 MiB active budget", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(
        0.5,
        0.012,
        "Five repeats, bootstrap 95% CI; 32 output tokens; restored real KV; thermally throttled GPU.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig("results/summary/14b-main-comparison.png", dpi=180)
    print("Saved main comparison")


if __name__ == "__main__":
    main()
