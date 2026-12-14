"""NVTX-bounded per-step metrics from Nsight SQLite exports."""

from .intervals import dur, overlap


def trace(db, r):
    win = db.execute("select start,end from NVTX_EVENTS where text=?", (r["label"],)).fetchall()
    assert len(win) == 1, win
    a, b = win[0]
    z = r["steps"] * 1e6

    def get(table, cols=""):
        return list(
            db.execute(
                "select start,end"
                + cols
                + " from CUPTI_ACTIVITY_KIND_"
                + table
                + " where start>=? and start<?",
                (a, b),
            )
        )

    kernels = get("KERNEL")
    copies = get("MEMCPY", ",copyKind,bytes")
    zero = (
        get("MEMSET")
        if db.execute(
            "select 1 from sqlite_master where name='CUPTI_ACTIVITY_KIND_MEMSET'"
        ).fetchone()
        else []
    )
    assert kernels and copies
    vals = {}
    lanes = []
    for k, name in [(1, "h2d"), (2, "d2h")]:
        ints = [(i, j) for i, j, v, n in copies if v == k]
        size = sum(n for i, j, v, n in copies if v == k)
        assert size >= r[name], (size, r[name], r["label"])
        vals[name + "_extra"] = size - r[name]
        vals[name + "_ms"] = dur(ints) / z
        vals[name + "_GBs"] = size / dur(ints)
        vals[name + "_overlap"] = 100 * overlap(ints, kernels) / dur(ints)
        lanes += ints
    active = kernels + [(i, j) for i, j, v, n in copies] + zero
    sync = get("SYNCHRONIZATION", ",syncType")
    for k, name in [(1, "event_sync"), (2, "stream_wait"), (3, "stream_sync"), (4, "context_sync")]:
        x = [(i, j) for i, j, v in sync if v == k]
        vals[name + "_calls"] = len(x) / r["steps"]
        vals[name + "_ms"] = dur(x) / z
    vals.update(
        kernel_ms=dur(kernels) / z,
        copy_ms=dur(lanes) / z,
        overlap_ms=overlap(lanes, kernels) / z,
        overlap_pct=100 * overlap(lanes, kernels) / dur(lanes),
        exposed_ms=(dur(lanes) - overlap(lanes, kernels)) / z,
        gap_ms=(b - a - dur(active)) / z,
        window_ms=(b - a) / z,
        other_ms=(dur(active) - dur(kernels + lanes)) / z,
        kernel_count=len(kernels) / r["steps"],
    )
    return vals
