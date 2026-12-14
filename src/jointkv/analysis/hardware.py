"""Report clock regimes for existing calibration runs."""

import json
from pathlib import Path

from jointkv.profiling.telemetry import annotate, interval_state, load_telemetry

__all__ = ["annotate", "interval_state", "load_telemetry"]
if __name__ == "__main__":
    files = sorted(
        p
        for pattern in [
            "pilot-calibration-*.jsonl",
            "supp-calibration-*.jsonl",
            "recheck-calibration-*.jsonl",
            "recovery-calibration-*.jsonl",
        ]
        for p in Path("results").glob(pattern)
        if "merged" not in p.name
    )
    report = []
    for p in files:
        rs = annotate([json.loads(s) for s in p.read_text().splitlines()])
        states = sorted(
            {r["hardware_regime"] for r in rs if r.get("status") == "ok"} - {"unobserved"}
        )
        report.append(
            dict(
                file=str(p),
                observed_regimes=states,
                inconsistent_clock_regimes=len(states) > 1 or "mixed_memory_clocks" in states,
                note="1–5-second host telemetry, exact decode interval when recorded, otherwise trial interval with utilization >= 50%; absence of a sample does not prove stable clocks.",
            )
        )
    Path("results/calibration-hardware-audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
