def main():
    import matplotlib

    from jointkv.analysis.rd11 import root
    from jointkv.profiling.intervals import dur, overlap

    matplotlib.use("Agg")
    import sqlite3

    import matplotlib.pyplot as plt
    import pandas as pd

    tr = pd.read_csv(root / "matched_trials.csv")
    rows = []
    for case, case_df in tr[tr.kind == "trace"].groupby("case"):
        with sqlite3.connect(
            "file:" + str(root / (case + ".sqlite")) + "?mode=ro", uri=True
        ) as con:
            names = dict(con.execute("select id,value from StringIds"))
            for r in case_df.itertuples():
                a, b = con.execute(
                    "select start,end from NVTX_EVENTS where text=?", (r.label,)
                ).fetchone()
                lanes = {k: [] for k in ["GEMM", "cat", "attention", "dequant", "other"]}
                for i, j, k in con.execute(
                    "select start,end,shortName from CUPTI_ACTIVITY_KIND_KERNEL where start>=? and start<?",
                    (a, b),
                ):
                    n = names[k].lower()
                    category = (
                        "GEMM"
                        if "gemm" in n
                        else "cat"
                        if "catarray" in n
                        else "attention"
                        if "flash_fwd" in n
                        else "dequant"
                        if "dequant" in n
                        else "other"
                    )
                    lanes[category].append((i, j))
                copies = list(
                    con.execute(
                        "select start,end,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY where start>=? and start<? and copyKind in (1,2)",
                        (a, b),
                    )
                )
                ints = [(i, j) for i, j, k in copies]
                row = dict(work=r.work, case=case, label=r.label, R=r.R, D=r.D, rep=r.rep)
                for name, lane in lanes.items():
                    row[name] = dur(lane) / 1e6 / r.steps
                    row[name + "_with_copy"] = overlap(lane, ints) / 1e6 / r.steps
                rows.append(row)
                if (
                    r.work == "14-8192-1"
                    and r.rep == 0
                    and (r.R, r.D) in [(11, 0), (10, 1), (9, 2), (7, 4)]
                ):
                    origin = con.execute(
                        "select start from NVTX_EVENTS where text='step_1' and start between ? and ?",
                        (a, b),
                    ).fetchone()[0]
                    if r.D == 0:
                        fig, axes = plt.subplots(4, 1, figsize=(11, 6), sharex=True)
                    ax = axes[[0, 1, 2, 4].index(r.D)]
                    for y, (lane, color) in enumerate(
                        [
                            (sum(lanes.values(), []), "#345780"),
                            ([(i, j) for i, j, k in copies if k == 1], "#d98429"),
                            ([(i, j) for i, j, k in copies if k == 2], "#158477"),
                        ]
                    ):
                        ax.broken_barh(
                            [
                                ((i - origin) / 1e6, (j - i) / 1e6)
                                for i, j in lane
                                if origin <= i < origin + 220e6
                            ],
                            (2 - y - 0.37, 0.74),
                            facecolors=color,
                        )
                    ax.set_yticks([2, 1, 0], ["Kernel", "H2D", "D2H"])
                    ax.set_xlim(0, 220)
                    ax.set_title(f"R={r.R}, D={r.D}", loc="left", fontsize=10)
                    ax.grid(axis="x", alpha=0.18)
                    ax.spines[["top", "right"]].set_visible(False)
    pd.DataFrame(rows).to_csv(root / "kernel_groups.csv", index=False)
    fig.suptitle(
        "Qwen2.5-14B · 8192 tokens · batch 1 · Nsight Systems · first matched trace block",
        fontsize=12,
    )
    axes[-1].set_xlabel("Time from start of second decode step (ms)")
    fig.tight_layout()
    for fmt in ["png", "pdf"]:
        fig.savefig(root / ("timeline." + fmt), dpi=170)


if __name__ == "__main__":
    main()
