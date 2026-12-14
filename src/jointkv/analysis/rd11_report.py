"""Keep full, clock-matched randomized blocks. Never select on latency."""


def main():
    import matplotlib
    import numpy as np
    import pandas as pd

    matplotlib.use("Agg")
    from pathlib import Path

    import matplotlib.pyplot as plt

    root = Path("results/rd11")
    d = pd.read_csv(root / "trials.csv")
    d["exact"] = (
        d.stable
        & (d.core_min == 810)
        & (d.core_max == 810)
        & (d.mem == 810)
        & (d.gen == 4)
        & (d.width == 8)
    )
    assert d.match.all() and d.budget_ok.all()
    assert not d[d.kind == "trace"][["h2d_extra", "d2h_extra"]].ne(0).any().any()
    groups = ["work", "case", "kind", "rep"]
    blocks = d.groupby(groups).agg(rows=("D", "size"), matched=("exact", "sum")).reset_index()
    blocks["include"] = (blocks.rows == 6) & (blocks.matched == 6)
    blocks.to_csv(root / "blocks.csv", index=False)
    g = d.merge(blocks[blocks.include][groups], on=groups)
    g.to_csv(root / "matched_trials.csv", index=False)
    rng = np.random.default_rng(20261213)

    def ci(x):
        a = np.array(x)
        return np.quantile(np.median(rng.choice(a, (10000, len(a))), axis=1), [0.025, 0.975])

    rows = []
    pairs = []
    for work, x in g.groupby("work"):
        for (r, k), v in x.groupby(["R", "D"]):
            t = v[v.kind == "time"]
            p = v[v.kind == "trace"]
            if not len(t) or not len(p):
                continue
            low, high = ci(t.tpot)
            row = dict(
                work=work,
                R=r,
                D=k,
                n_time=len(t),
                n_trace=len(p),
                tpot=t.tpot.median(),
                lo=low,
                hi=high,
                tokens_s=1000 * t.b.iloc[0] / t.tpot.median(),
                peak=t.peak.max(),
                reserved=t.reserved.max(),
                delta=t.delta.max(),
                budget=t.budget.iloc[0],
                h2d_MiB=t.h2d_MiB.median(),
                d2h_MiB=t.d2h_MiB.median(),
                trace_tpot=p.tpot.median(),
            )
            for col in [
                "kernel_ms",
                "h2d_ms",
                "d2h_ms",
                "h2d_GBs",
                "d2h_GBs",
                "h2d_overlap",
                "d2h_overlap",
                "copy_ms",
                "overlap_ms",
                "overlap_pct",
                "gap_ms",
                "wait_ms",
                "exposed_ms",
                "other_ms",
                "window_ms",
                "event_sync_ms",
                "context_sync_ms",
                "stream_wait_ms",
                "stream_sync_ms",
                "stream_wait_calls",
                "event_sync_calls",
                "kernel_count",
            ]:
                row[col] = p[col].median()
            rows.append(row)
        for kind, u in x.groupby("kind"):
            for first, last in [
                ((10, 1), (9, 2)),
                ((9, 1), (9, 2)),
                ((10, 1), (9, 1)),
                ((9, 2), (8, 3)),
                ((11, 0), (10, 1)),
            ]:
                w = u.set_index(["R", "D", "case", "rep"]).sort_index()
                for col in (
                    ["tpot"]
                    if kind == "time"
                    else [
                        "tpot",
                        "kernel_ms",
                        "exposed_ms",
                        "gap_ms",
                        "other_ms",
                        "overlap_pct",
                        "wait_ms",
                        "copy_ms",
                        "overlap_ms",
                    ]
                ):
                    diff = w.loc[last][col] - w.loc[first][col]
                    l, h = ci(diff)
                    pairs.append(
                        dict(
                            work=work,
                            kind=kind,
                            change=f"{first[0]}/{first[1]} to {last[0]}/{last[1]}",
                            metric=col,
                            n=len(diff),
                            negative=int((diff < 0).sum()),
                            mean=diff.mean(),
                            median=diff.median(),
                            low=l,
                            high=h,
                        )
                    )
    pd.DataFrame(pairs).to_csv(root / "paired.csv", index=False)
    s = pd.DataFrame(rows).sort_values(["work", "D", "R"], ascending=[True, True, False])
    s.to_csv(root / "matched.csv", index=False)
    print(blocks.groupby(["work", "kind"]).include.sum())
    print(
        s[
            [
                "work",
                "R",
                "D",
                "n_time",
                "n_trace",
                "tpot",
                "delta",
                "trace_tpot",
                "overlap_pct",
                "kernel_ms",
                "exposed_ms",
                "gap_ms",
                "wait_ms",
            ]
        ]
        .round(1)
        .to_string(index=False)
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    labels = {
        "14-8192-1": "Qwen 14B · 8K × 1",
        "14-4096-1": "Qwen 14B · 4K × 1",
        "14-4096-2": "Qwen 14B · 4K × 2",
        "7-8192-1": "Qwen 7B · 8K × 1",
        "8-8192-1": "Llama 8B · 8K × 1",
    }
    for i, (work, v) in enumerate(s[s.R + s.D == 11].groupby("work")):
        for ax, col in zip(axes.ravel(), ["tpot", "overlap_pct", "exposed_ms", "wait_ms"]):
            y = v[col] / v[col].iloc[1] if col == "tpot" else v[col]
            ax.plot(v.D, y, marker=["o", "s", "D", "^", "v"][i], label=labels[work], lw=1.7)
    for ax, title in zip(
        axes.ravel(),
        [
            "TPOT relative to R10/D1 · lower is better",
            "Transfer time overlapping kernels (%)",
            "Copies outside kernels (ms/step)",
            "Compute-stream wait interval (ms/step)",
        ],
    ):
        ax.set_xticks(range(5), ["11 / 0", "10 / 1", "9 / 2", "8 / 3", "7 / 4"])
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0, 0].axhline(1, ls=":", color="k")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.supxlabel(
        "Resident layers / prefetch distance   •   uniform placement   •   observed 810 MHz core and memory",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.91))
    for fmt in ["png", "pdf"]:
        fig.savefig(root / ("sweep." + fmt), dpi=180)


if __name__ == "__main__":
    main()
