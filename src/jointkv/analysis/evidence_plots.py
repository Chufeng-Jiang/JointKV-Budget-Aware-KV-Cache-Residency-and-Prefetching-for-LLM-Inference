"""Scientific figures from actual completed evaluation records only."""


def main():
    from pathlib import Path

    import matplotlib
    import numpy as np
    import pandas as pd

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path("results/summary")
    df = pd.read_csv(out / "aggregates.csv")
    raw = pd.read_csv(out / "all_rows.csv")

    def sel(d):
        return (
            d.model.str.contains("14B")
            & (d.context == 8192)
            & (d.batch == 1)
            & (d.output_length == 32)
            & (d.dataset == "datasets/longbench.jsonl")
            & (d.measurement_scope == "decode_only_restored_real_kv")
            & (d.hardware_regime == "mem_810")
        )

    main = df[sel(df) & (df.n >= 5)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for method, g in main.groupby("method"):
        if method not in ["hf", "combined", "jointkv"]:
            continue
        for ax, col in zip(axes, ["peak_allocated_mib", "peak_reserved_mib"]):
            g = g.sort_values(col)
            ax.plot(g[col] / 1024, g.median_tokens_s, "o-", label=method)
            if method == "jointkv":
                for _, r in g.iterrows():
                    ax.annotate(
                        f"{int(r.kv_budget_mib)} MiB",
                        (r[col] / 1024, r.median_tokens_s),
                        xytext=(3, 5),
                        textcoords="offset points",
                        fontsize=7,
                    )
    for ax, kind in zip(axes, ["allocated", "reserved"]):
        ax.set(xlabel=f"Measured peak {kind} (GiB)", ylabel="Decode output tokens/s")
        ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("14B / 8K: measured memory vs decode throughput", fontsize=12)
    fig.text(
        0.5,
        0.005,
        "32 outputs; five repeats per method; real KV restoration; thermally throttled GPU.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "14b-memory-throughput.png", dpi=180)
    plt.close(fig)

    rs = raw[sel(raw) & (raw.kv_budget_mib == 512) & (raw.status == "ok")]
    names = ["hf", "sync", "fixed", "adaptive_d", "residency", "combined", "jointkv"]
    rs = rs[rs.method.isin(names)].copy()
    rs["H2D"] = rs.decode_h2d_bytes / rs.decode_steps / 2**30
    rs["D2H"] = rs.decode_d2h_bytes / rs.decode_steps / 2**30
    trans = rs.groupby("method")[["H2D", "D2H"]].median().reindex(names).dropna()
    trans.to_csv(out / "14b-transfer-per-step.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(trans))
    ax.bar(x - 0.18, trans.H2D, 0.36, label="H2D")
    ax.bar(x + 0.18, trans.D2H, 0.36, label="D2H")
    ax.set_xticks(x, trans.index, rotation=20)
    ax.set_ylabel("Cache copy GiB / decode step")
    ax.set_title("14B / 8K / 512 MiB: observed cache copy calls")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(
        0.5,
        0.005,
        "Counts cache copy calls; not PCIe hardware counters. Decode excludes initial restoration.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "14b-transfer-volume.png", dpi=180)
    plt.close(fig)
    print("Saved memory and transfer figures")


if __name__ == "__main__":
    main()
