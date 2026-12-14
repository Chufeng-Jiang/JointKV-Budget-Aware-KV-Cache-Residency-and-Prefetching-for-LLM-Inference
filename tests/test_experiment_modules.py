"""CPU-only checks for the experiment entry points and trace accounting."""

import json
import sys

import pytest

from jointkv.analysis.intervals import dur, overlap
from jointkv.experiments import plan
from jointkv.experiments.benchmark import parse_args
from jointkv.experiments.plans import calibration_jobs, layer_bytes


@pytest.mark.parametrize("number", range(1, 8))
def test_dry_plan_uses_benchmark_module(tmp_path, monkeypatch, number):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    monkeypatch.setattr(sys, "argv", ["plan", "--experiment", str(number)])
    plan.main()
    commands = json.loads((tmp_path / f"configs/exp{number}-plan.json").read_text())
    assert commands
    for command in commands:
        assert command[:3] == [sys.executable, "-m", "jointkv.experiments.benchmark"]
        args = parse_args(command[3:])
        assert args.results.startswith(f"results/exp{number}/")


def test_overlapping_streams_are_counted_once():
    kernels = [(10, 20), (2, 5), (4, 8)]
    copies = [(0, 6), (4, 7), (18, 21)]
    assert dur(copies) == 10
    assert overlap(kernels, copies) == 7


def test_calibration_budget_grid():
    from types import SimpleNamespace

    cfg = SimpleNamespace(
        num_hidden_layers=48,
        num_key_value_heads=8,
        hidden_size=5120,
        num_attention_heads=40,
        intermediate_size=13824,
    )
    assert layer_bytes(cfg, 1, 8192) == 32 * 2**20
    args = parse_args(["--context", "8192", "--grid", "pilot"])
    jobs = calibration_jobs(args, cfg)
    assert len(jobs) == len(set(jobs))
    assert {c.placement for _, c in jobs} == {"front", "back", "uniform", "grouped"}


def test_selected_methods_do_not_report_unrequested_calibration(tmp_path):
    from types import SimpleNamespace

    from jointkv.experiments.plans import evaluation_jobs

    cfg = SimpleNamespace(
        num_hidden_layers=48,
        num_key_value_heads=8,
        hidden_size=5120,
        num_attention_heads=40,
        intermediate_size=13824,
    )
    path = tmp_path / "calibration.jsonl"
    args = parse_args(["--methods", "hf", "jointkv", "--calibration", str(path)])
    path.write_text(
        json.dumps(
            dict(
                status="ok",
                split="calibration",
                model=args.model,
                context=args.context,
                batch=args.batch,
                configuration=dict(ratio=1, distance=0),
                tpot_ms=1,
            )
        )
    )
    errors = []
    jobs = evaluation_jobs(args, cfg, errors.append)
    assert "jointkv" in dict(jobs)
    assert not errors
    args.methods.append("adaptive_d")
    evaluation_jobs(args, cfg, errors.append)
    assert [e["method"] for e in errors] == ["adaptive_d"]
