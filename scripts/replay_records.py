"""Recompute the published aggregates in a fresh directory without GPU inference."""

import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "docs/records"


def unpack(extension):
    for name in ("gpu.csv", "resume.csv"):
        (extension / name).write_bytes(gzip.decompress((RECORDS / (name + ".gz")).read_bytes()))
    with gzip.open(RECORDS / "extension.jsonl.gz", "rt") as records:
        for line in records:
            case, kind, row = json.loads(line)
            if not re.fullmatch(r"[0-9]+-[0-9]+-[0-9]+", case) or kind not in {
                "cal",
                "eval",
                "verify",
                "skip",
            }:
                raise ValueError((case, kind))
            folder = extension / case
            folder.mkdir(exist_ok=True)
            (folder / "done").touch()
            if "output_sha256" in row:
                # The original analyzer only tests equality. No tokens can be decoded here.
                row["output_ids"] = row.pop("output_sha256")
            with (folder / (kind + ".jsonl")).open("a") as target:
                print(json.dumps(row), file=target)


def main():
    work = Path(tempfile.mkdtemp(prefix="jointkv-replay-"))
    print(f"Replay directory: {work}", flush=True)
    sweep = work / "results/rd11"
    extension = work / "results/extension"
    for folder in (sweep, extension):
        folder.mkdir(parents=True)
    shutil.copyfile(RECORDS / "trials.csv", sweep / "trials.csv")
    unpack(extension)
    for module in ("rd11_report", "extension"):
        subprocess.run(
            [sys.executable, "-m", "jointkv.analysis." + module],
            cwd=work,
            env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
            check=True,
        )
    for folder, files in [
        (sweep, ["blocks", "matched", "paired"]),
        (
            extension,
            ["summary", "correctness", "audit", "coverage", "migration", "skips", "restart"],
        ),
    ]:
        for name in files:
            filename = name + ".csv"
            reference = RECORDS / filename
            if not reference.exists():
                reference = ROOT / "docs/figures" / filename
            pd.testing.assert_frame_equal(
                pd.read_csv(folder / filename),
                pd.read_csv(reference),
                check_exact=False,
                rtol=1e-9,
                atol=1e-9,
            )
            print(f"Verified {filename}")


if __name__ == "__main__":
    main()
