"""Source identity shared by benchmark records and reproducibility snapshots."""

import hashlib
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parents[1]


def algorithm_digest():
    digest = hashlib.sha256()
    for file in sorted(PACKAGE.rglob("*")):
        if (
            file.is_file()
            and file.suffix in {".py", ".inc"}
            and file.relative_to(PACKAGE).parts[0] not in {"analysis", "workflows", "tools"}
        ):
            digest.update(file.relative_to(PACKAGE).as_posix().encode() + b"\0")
            digest.update(file.read_bytes())
    return digest.hexdigest()
