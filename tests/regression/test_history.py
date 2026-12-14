"""Rebuild the original RD11 CSV tables in isolation. Local trace artifacts required."""
from pathlib import Path
import subprocess
import sys
import pytest

def test_rd11_history(tmp_path):
    source=Path("results/rd11").resolve()
    if not source.is_dir() or not list(source.glob("*.sqlite")):
        pytest.skip("RD11 traces unavailable")
    dest=tmp_path/"results/rd11"
    dest.mkdir(parents=True)
    for pattern in ("*.jsonl","*.sqlite","*-gpu.csv"):
        for artifact in source.glob(pattern):
            (dest/artifact.name).symlink_to(artifact)
    subprocess.run([sys.executable,"-m","jointkv","analyze","rd11"],cwd=tmp_path,check=True)
    for name in ("trials","stable","summary","matched_trials","matched","paired","blocks","kernel_groups"):
        path=dest/(name+".csv")
        assert not path.is_symlink()
        assert path.read_bytes()==(source/path.name).read_bytes(),name
