"""Interval-union analysis of actual Nsight GPU kernel and H2D/D2H events."""


def main():
    import json
    import sqlite3
    from pathlib import Path

    import matplotlib
    import pandas as pd

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from jointkv.profiling.intervals import duration, intersection, union
    from jointkv.profiling.telemetry import interval_state, load_telemetry

    telemetry = load_telemetry()
    records = []
    tracks = []
    for variant in ["hf", "combined", "jointkv"]:
        path = Path(f"profiling/14b-{variant}.sqlite")
        if not path.exists():
            continue
        con = sqlite3.connect(path)
        tables = {x[0] for x in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        required = {"CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY"}
        if not required <= tables:
            raise RuntimeError(f"{path}: missing GPU trace tables {required - tables}")
        kernels = union(con.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchall())
        copies = con.execute(
            "SELECT start,end,copyKind,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY"
        ).fetchall()
        labels = {}
        if "ENUM_CUDA_MEMCPY_OPER" in tables:
            labels = dict(con.execute("SELECT id,label FROM ENUM_CUDA_MEMCPY_OPER").fetchall())
        # CUDA CUPTI ABI: 1=HtoD, 2=DtoH; verify exported enum labels when present.
        for kind, expected in [(1, "Host-to-Device"), (2, "Device-to-Host")]:
            if kind in labels and labels[kind] != expected:
                raise RuntimeError(f"Unexpected copy enum mapping: {labels}")
        h2d = union([(a, b) for a, b, k, n in copies if k == 1])
        d2h = union([(a, b) for a, b, k, n in copies if k == 2])
        transfer = union(h2d + d2h)
        combined = union(kernels + transfer)
        if not combined:
            raise RuntimeError("Empty GPU trace")
        start = combined[0][0]
        stop = combined[-1][1]
        wall = stop - start
        overlap = duration(intersection(kernels, transfer))
        epoch = con.execute(
            "SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME LIMIT 1"
        ).fetchone()[0]
        hardware = interval_state(
            telemetry,
            pd.Timestamp(epoch + start, unit="ns", tz="UTC"),
            pd.Timestamp(epoch + stop, unit="ns", tz="UTC"),
        )
        records.append(
            dict(
                variant=variant,
                **hardware,
                gpu_activity_window_ms=wall / 1e6,
                kernel_union_ms=duration(kernels) / 1e6,
                transfer_union_ms=duration(transfer) / 1e6,
                kernel_transfer_overlap_ms=overlap / 1e6,
                transfer_union_overlapped_fraction=overlap / max(1, duration(transfer)),
                no_kernel_or_transfer_ms=(wall - duration(combined)) / 1e6,
                h2d_bytes=sum(n for a, b, k, n in copies if k == 1),
                d2h_bytes=sum(n for a, b, k, n in copies if k == 2),
                copy_enum_labels=labels,
                decode_steps=32,
                note="Independent instrumented run. Kernel activity includes all CUDA kernels, not only attention. Copy bytes include all traced H2D/D2H operations, not only KV. Interval unions avoid double counting concurrency.",
            )
        )
        nvtx = con.execute(
            "SELECT start FROM NVTX_EVENTS WHERE text=? LIMIT 1", ("decode_step_8",)
        ).fetchone()
        origin = nvtx[0] if nvtx else start
        tracks.append((variant + " / " + hardware["hardware_regime"], origin, [kernels, h2d, d2h]))
        con.close()
    if not records:
        raise RuntimeError("No exported Nsight traces")
    Path("profiling/overlap-summary.json").write_text(json.dumps(records, indent=2))
    fig, axes = plt.subplots(
        len(tracks), 1, figsize=(11, 2.2 * len(tracks)), sharex=True, squeeze=False
    )
    colors = ["#3478a5", "#eb984e", "#61aa78"]
    for ax, (variant, start, lanes) in zip(axes[:, 0], tracks):
        for y, (intervals, color) in enumerate(zip(lanes, colors)):
            clipped = [
                (max(0, (a - start) / 1e6), min(200, (b - start) / 1e6) - max(0, (a - start) / 1e6))
                for a, b in intervals
                if a < start + 200e6 and b > start
            ]
            ax.broken_barh(clipped, (y - 0.3, 0.6), facecolors=color)
        ax.set_yticks(range(3), ["GPU kernels", "H2D copies", "D2H copies"])
        ax.set_xlim(0, 200)
        ax.set_title(variant, loc="left")
        ax.grid(axis="x", alpha=0.2)
    axes[-1, 0].set_xlabel("Milliseconds from decode_step_8 start (200 ms shown)")
    regimes = {r["hardware_regime"] for r in records}
    warning = (
        " — CLOCK MISMATCH: not a controlled comparison"
        if len(regimes) > 1 or "mixed_memory_clocks" in regimes
        else ""
    )
    fig.suptitle("Nsight: 14B / 8K" + warning, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig("profiling/timeline.png", dpi=180)
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
