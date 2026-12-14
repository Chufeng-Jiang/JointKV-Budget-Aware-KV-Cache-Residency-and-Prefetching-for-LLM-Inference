"""Join host telemetry to each recorded trial without altering raw results."""

from pathlib import Path

import pandas as pd


def load_telemetry():
    parts = []
    for p in Path("results").glob("gpu-telemetry*.csv"):
        if p.stat().st_size < 100:
            continue
        d = pd.read_csv(p, skipinitialspace=True)
        d.columns = d.columns.str.strip()
        d["utc"] = (
            pd.to_datetime(d.timestamp, errors="coerce")
            .dt.tz_localize("America/New_York")
            .dt.tz_convert("UTC")
        )
        for src, dst in [
            ("clocks.current.memory [MHz]", "memory_mhz"),
            ("clocks.current.graphics [MHz]", "core_mhz"),
            ("utilization.gpu [%]", "util"),
        ]:
            d[dst] = pd.to_numeric(d[src].astype(str).str.extract(r"([0-9.]+)")[0], errors="coerce")
        parts.append(d)
    return (
        pd.concat(parts, ignore_index=True).dropna(subset=["utc"]).sort_values("utc")
        if parts
        else pd.DataFrame()
    )


def interval_state(telemetry, start, end, minimum_utilization=50):
    if not start or not end or telemetry.empty:
        return {"hardware_regime": "unobserved", "telemetry_samples": 0}
    lo = pd.Timestamp(start)
    hi = pd.Timestamp(end)
    d = telemetry[
        (telemetry.utc >= lo) & (telemetry.utc <= hi) & (telemetry.util >= minimum_utilization)
    ]
    clocks = sorted(d.memory_mhz.dropna().unique().astype(int).tolist())
    label = (
        "unobserved"
        if not clocks
        else ("mem_" + str(clocks[0]) if len(clocks) == 1 else "mixed_memory_clocks")
    )
    return dict(
        hardware_regime=label,
        telemetry_samples=len(d),
        memory_clocks_mhz=clocks,
        core_clock_min_mhz=float(d.core_mhz.min()) if len(d) else None,
        core_clock_max_mhz=float(d.core_mhz.max()) if len(d) else None,
    )


def annotate(records):
    telemetry = load_telemetry()
    for r in records:
        r.update(
            interval_state(
                telemetry,
                r.get("decode_started_utc", r.get("trial_started_utc")),
                r.get("decode_finished_utc", r.get("trial_finished_utc")),
                minimum_utilization=0 if r.get("decode_started_utc") else 50,
            )
        )
    return records


def clock(root: Path):
    data = []
    for p in root.glob("*-gpu.csv"):
        d = pd.read_csv(p, skipinitialspace=True)
        d.columns = ["timestamp", "core", "mem", "gen", "width", "util", "temp", "power"]
        d["ns"] = (
            pd.to_datetime(d.timestamp, errors="coerce")
            .dt.tz_localize("America/New_York")
            .dt.tz_convert("UTC")
            .astype("datetime64[ns, UTC]")
            .astype("int64")
        )
        for k in d.columns[1:-1]:
            d[k] = pd.to_numeric(d[k].astype(str).str.split().str[0], errors="coerce")
        data.append(d)
    return pd.concat(data).sort_values("ns")
