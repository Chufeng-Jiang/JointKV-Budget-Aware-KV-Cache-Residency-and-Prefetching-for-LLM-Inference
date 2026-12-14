def main():
    import json
    import statistics
    from pathlib import Path

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = Path("results/pilot-calibration-Qwen2.5-14B-Instruct-bnb-4bit-8192.jsonl")
    rows = [json.loads(s) for s in p.read_text().splitlines()]
    configs = [(11, 0), (10, 1), (9, 2), (7, 4)]
    values = []
    low = []
    high = []
    for r, d in configs:
        ts = [
            x["tpot_ms"] / 1000
            for x in rows
            if x["status"] == "ok"
            and round(x["configuration"]["ratio"] * 48) == r
            and x["configuration"]["distance"] == d
            and x["configuration"]["placement"] == "uniform"
        ]
        m = statistics.median(ts)
        values.append(m)
        low.append(m - min(ts))
        high.append(max(ts) - m)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(
        range(4),
        values,
        color=["#607d8b", "#3995bd", "#1c9373", "#67b8a8"],
        width=0.65,
        yerr=[low, high],
        capsize=4,
    )
    ax.set_xticks(range(4), [f"R={r}, D={d}" for r, d in configs])
    ax.set_ylabel("Decode seconds/token (lower is better)")
    ax.set_xlabel("Same planned slots: R + D = 11")
    ax.set_title("Qwen2.5-14B, 8K context — calibration only")
    ax.set_ylim(0, max(values) * 1.2)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.025,
            f"{value:.3f}",
            ha="center",
            fontsize=10,
        )
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(
        0.5,
        0.01,
        "Two repeats; whiskers show min–max. All measured GPU increments <512 MiB.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig("results/calibration-allocation.png", dpi=180)
    print("Saved results/calibration-allocation.png")


if __name__ == "__main__":
    main()
