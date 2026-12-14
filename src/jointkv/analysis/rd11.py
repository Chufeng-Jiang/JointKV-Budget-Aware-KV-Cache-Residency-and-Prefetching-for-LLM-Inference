"""Join per-trial Nsight interval unions and uninstrumented timings."""

import json
import sqlite3
from pathlib import Path

import pandas as pd

from jointkv.profiling.nsight import trace
from jointkv.profiling.telemetry import clock

root = Path("results/rd11")


def main():
    gpu = clock(root)
    raw = []
    for path in sorted(root.glob("*.jsonl")):
        dbpath = root / (path.stem.rsplit("-", 1)[0] + ".sqlite")
        if path.stem.endswith("trace") and not dbpath.exists():
            continue
        db = (
            sqlite3.connect("file:" + str(dbpath) + "?mode=ro", uri=True)
            if path.stem.endswith("trace")
            else None
        )
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if db:
                r.update(trace(db, r))
            r["work"] = "-".join(r["case"].split("-")[:3])
            g = gpu[(gpu.ns >= r["start"]) & (gpu.ns <= r["end"])]
            q = (
                len(g) >= 3
                and g.mem.nunique() == 1
                and g.core.max() <= 1.05 * g.core.min()
                and g["gen"].nunique() == 1
                and g.width.nunique() == 1
            )
            r.update(
                samples=len(g),
                core_min=g.core.min(),
                core_max=g.core.max(),
                core=g.core.median(),
                mem=g.mem.median(),
                gen=g.gen.min(),
                width=g.width.min(),
                stable=q,
                temp=g.temp.max(),
                power=g.power.mean(),
                budget_ok=r["delta"] <= r["budget"],
            )
            for k in ["h2d", "d2h"]:
                r[k + "_MiB"] = r[k] / 2**20 / r["steps"]
            raw.append(r)
        if db:
            db.close()
    refs = {}
    for r in raw:
        key = r["work"]
        if key not in refs or len(refs[key][0]) < len(r["ids"][0]):
            refs[key] = r["ids"]
    for r in raw:
        r["match"] = r["ids"] == [seq[: r["steps"] + 1] for seq in refs[r["work"]]]
    df = pd.DataFrame(raw)
    df.to_csv(root / "trials.csv", index=False)
    keys = ["work", "kind", "D", "R"]
    for name, data in [("summary", df), ("stable", df[df.stable])]:
        by = keys + (["mem", "gen", "width"] if name == "stable" else [])
        groups = data.groupby(by)
        s = groups.median(numeric_only=True)
        s["n"] = groups.size()
        s["max_delta"] = groups.delta.max()
        s["max_reserved"] = groups.reserved.max()
        s["min_core"] = groups.core_min.min()
        s["max_core"] = groups.core_max.max()
        s["min_tpot"] = groups.tpot.min()
        s["max_tpot"] = groups.tpot.max()
        s.to_csv(root / (name + ".csv"))
    print(
        df.groupby(["case", "kind"]).agg(
            n=("rep", "size"),
            stable=("stable", "sum"),
            match=("match", "sum"),
            within=("budget_ok", "sum"),
        )
    )
    print(df[df.stable].groupby(["case", "kind", "mem"]).core.agg(["size", "min", "max"]))


if __name__ == "__main__":
    main()
