"""Backward-compatible benchmark entry point."""

import os
from pathlib import Path

from jointkv.config import parse_args


def main(argv=None):
    config = parse_args(argv)
    os.environ.setdefault("HF_HOME", str(Path(".cache/huggingface").resolve()))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from jointkv.benchmark.runner import BenchmarkRunner

    return BenchmarkRunner(config).run()


if __name__ == "__main__":
    main()
