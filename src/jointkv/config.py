"""Typed benchmark options. CLI overrides YAML, which overrides historical defaults."""

import argparse
from dataclasses import asdict, dataclass, fields
from functools import lru_cache
from pathlib import Path

import yaml

DEFAULT_CONFIGS = Path(__file__).resolve().parents[2] / "configs"


@lru_cache
def settings(name: str) -> dict:
    local = Path("configs") / name
    path = local if local.is_file() else DEFAULT_CONFIGS / name
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def model_path(alias: str) -> str:
    entry = settings("models.yaml")["models"].get(alias)
    return "models/" + entry["source"].split("/")[-1] if entry else alias


@dataclass(slots=True)
class BenchmarkConfig:
    model: str = "qwen14b"
    context: int = 2048
    batch: int = 1
    output: int = 128
    budget: int = 2048
    repeats: int = 5
    mode: str = "evaluate"
    calibration: str = "results/calibration.jsonl"
    results: str = "results/measurements.jsonl"
    profile: bool = False
    total_budget: int = 12288
    time_limit: int = 7200
    grid: str = "full"
    methods: list[str] | None = None
    split: str | None = None
    document_index: int = 0
    dataset: str = "datasets/longbench.jsonl"
    decode_only: bool = False
    focus_budget: int = 512
    run_dir: str | None = None

    def validate(self) -> None:
        defaults = BenchmarkConfig()
        for key, value in asdict(self).items():
            if key in ("methods", "split", "run_dir") and value is None:
                continue
            if key == "methods":
                if (
                    not isinstance(value, list)
                    or not value
                    or not all(isinstance(m, str) and m for m in value)
                ):
                    raise ValueError("methods must be a nonempty list of names")
                continue
            expected = str if key in ("split", "run_dir") else type(getattr(defaults, key))
            if type(value) is not expected or value == "":
                raise ValueError(f"invalid {key}: expected {expected.__name__}")
            if expected is int and value < (
                0 if key in ("document_index", "repeats", "time_limit") else 1
            ):
                raise ValueError(f"invalid {key}: {value}")
        if self.output < 2:
            raise ValueError("output must include at least one timed decode step")


CHOICES = {
    "mode": ("calibrate", "evaluate", "correctness"),
    "grid": ("resident", "pilot", "compact", "full"),
    "split": ("calibration", "test"),
}


def parse_args(argv=None) -> BenchmarkConfig:
    parser = argparse.ArgumentParser(
        description="JointKV workload. Explicit options override --config."
    )
    parser.add_argument("--config", type=Path, help="YAML file containing benchmark defaults")
    defaults = BenchmarkConfig()
    for field in fields(defaults):
        key = field.name
        value = getattr(defaults, key)
        kw = {}
        if isinstance(value, bool):
            kw["action"] = argparse.BooleanOptionalAction
        elif key == "methods":
            kw["nargs"] = "+"
        else:
            kw["type"] = int if isinstance(value, int) else str
        if key in CHOICES:
            kw["choices"] = CHOICES[key]
        parser.add_argument("--" + key.replace("_", "-"), default=argparse.SUPPRESS, **kw)
    args = vars(parser.parse_args(argv))
    path = args.pop("config")
    if "run_dir" in args and "results" in args:
        parser.error("choose --run-dir or --results")
    try:
        values = yaml.safe_load(path.read_text(encoding="utf-8")) if path else {}
        if not isinstance(values, dict) or not set(values) <= set(asdict(defaults)):
            raise ValueError("expected a mapping of known benchmark options (use underscores)")
        cfg = BenchmarkConfig(**(values | args))
        cfg.validate()
        for key, choices in CHOICES.items():
            value = getattr(cfg, key)
            if value is not None and value not in choices:
                raise ValueError(f"invalid {key}: {value}")
        cfg.model = model_path(cfg.model)
        return cfg
    except (ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
