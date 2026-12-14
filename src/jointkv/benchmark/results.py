"""Append benchmark records in the original JSONL schema."""

import datetime
import hashlib
import json
from pathlib import Path

from jointkv.config import BenchmarkConfig
from jointkv.tools.provenance import algorithm_digest


class ResultWriter:
    def __init__(self, config: BenchmarkConfig, runner: Path):
        if config.run_dir:
            run_dir = Path(config.run_dir)
            run_dir.mkdir(parents=True, exist_ok=False)
            self.path = run_dir / "measurements.jsonl"
        else:
            self.path = Path(config.results)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata = dict(
            started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            runner_sha256=hashlib.sha256(runner.read_bytes()).hexdigest(),
            compute_dtype="float16",
            kv_dtype="float16",
            weight_quantization="bnb_nf4_double",
            attention_backend="sdpa",
            prefill_chunk=512,
            algorithm_sha256=algorithm_digest(),
            dataset=config.dataset,
            decode_only=config.decode_only,
        )

        if config.run_dir:
            self._record_manifest(config)

    def _record_manifest(self, config: BenchmarkConfig) -> None:
        import importlib.metadata
        import platform
        from dataclasses import asdict

        from jointkv.tools.provenance import ROOT

        options = asdict(config)
        options["results"] = str(self.path)
        material = json.dumps(options, sort_keys=True).encode()
        model = Path(config.model) / "jointkv-source.json"
        data = Path(config.dataset)
        revision = None
        if (ROOT / ".git").exists():
            import subprocess

            revision = (
                subprocess.run(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
                ).stdout.strip()
                or None
            )
        versions = {}
        for package in ("torch", "transformers", "bitsandbytes", "accelerate"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                continue
        record = dict(
            **self.metadata,
            config=options,
            git_commit=revision,
            config_sha256=hashlib.sha256(material).hexdigest(),
            model_revision=json.loads(model.read_text()).get("revision")
            if model.exists()
            else None,
            dataset_sha256=hashlib.sha256(data.read_bytes()).hexdigest()
            if data.is_file()
            else None,
            python=platform.python_version(),
            versions=versions,
        )
        self.path.with_name("manifest.json").write_text(json.dumps(record, indent=2))

    def __call__(self, row: dict) -> None:
        row.update(self.metadata)
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(
            json.dumps({k: v for k, v in row.items() if k not in {"output_ids", "traceback"}}),
            flush=True,
        )
