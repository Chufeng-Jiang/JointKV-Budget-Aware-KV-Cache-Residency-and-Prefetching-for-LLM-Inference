"""Aggregate only evaluation records, excluding duplicate merged calibration."""


def main():
    import subprocess
    import sys
    from pathlib import Path

    patterns = [
        "pilot-evaluation-*.jsonl",
        "pilot-budget-*.jsonl",
        "pilot-pg19.jsonl",
        "serial-evaluation.jsonl",
        "supp-evaluation-*.jsonl",
        "supp-budget-2048.jsonl",
        "recovery-evaluation-*.jsonl",
        "recheck-evaluation-*.jsonl",
        "supp-output-128.jsonl",
        "supp-sharegpt.jsonl",
        "supp-end-to-end.jsonl",
    ]
    for old_plot in Path("results/summary").glob("*.png"):
        old_plot.unlink()  # regenerate this dedicated analysis-output directory
    files = sorted(
        {str(p) for pattern in patterns for p in Path("results").glob(pattern) if p.stat().st_size}
    )
    for script, args in [
        ("jointkv.analysis.summarize", files),
        ("jointkv.analysis.check_outputs", files),
        ("jointkv.analysis.main_plot", []),
        ("jointkv.analysis.evidence_plots", []),
        ("jointkv.analysis.hardware", []),
        ("jointkv.analysis.audit", []),
        ("jointkv.analysis.report", []),
        ("jointkv.tools.snapshot", []),
    ]:
        subprocess.run([sys.executable, "-m", script] + args, check=True)


if __name__ == "__main__":
    main()
