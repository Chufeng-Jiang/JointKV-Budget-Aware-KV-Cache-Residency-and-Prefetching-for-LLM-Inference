"""CLI, configuration and record writing without model initialization."""

import json
from pathlib import Path

import pytest

from jointkv.benchmark.results import ResultWriter
from jointkv.cli import main
from jointkv.config import parse_args


def test_precedence_and_model_alias(tmp_path, capsys):
    cfg = tmp_path / "run.yaml"
    cfg.write_text("model: qwen7b\ncontext: 4096\ndecode_only: true\n")
    main(["validate", "--config", str(cfg), "--context", "128", "--no-decode-only"])
    values = json.loads(capsys.readouterr().out)
    assert values["context"] == 128 and not values["decode_only"]
    assert values["model"] == "models/Qwen2.5-7B-Instruct-bnb-4bit"


@pytest.mark.parametrize(
    "text", ["unknown: 1", "batch: -1", "output: 1", "profile: 1", "methods: hf", "mode: bogus"]
)
def test_invalid_settings(tmp_path, text):
    cfg = tmp_path / "run.yaml"
    cfg.write_text(text)
    with pytest.raises(SystemExit) as exc:
        parse_args(["--config", str(cfg)])
    assert exc.value.code == 2


def test_isolated_output_refuses_reuse(tmp_path):
    root = tmp_path / "trial"
    cfg = parse_args(
        ["--run-dir", str(root), "--dataset", str(tmp_path / "input"), "--model", "custom"]
    )
    save = ResultWriter(cfg, Path(__file__))
    save({"status": "ok"})
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["config"]["model"] == "custom"
    assert len(manifest["config_sha256"]) == 64
    with pytest.raises(FileExistsError):
        ResultWriter(cfg, Path(__file__))
    assert len((root / "measurements.jsonl").read_text().splitlines()) == 1
