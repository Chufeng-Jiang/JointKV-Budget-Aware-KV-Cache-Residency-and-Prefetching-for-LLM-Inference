"""Command dispatcher. Never import GPU libraries for planning or analysis."""

import argparse
import importlib.metadata
import json
import subprocess
import sys

from .config import parse_args, settings
from .tools.provenance import ROOT

COMMANDS = {
    "run": ("experiments.benchmark", "Run one benchmark with CLI or YAML options"),
    "plan": ("experiments.plan", "Generate a matrix, or run it with --execute"),
    "study": ("workflows.run_study", "Run the time-bounded study"),
    "pilot": ("workflows.run_pilot", "Run the pilot study"),
}


def doctor():
    from .tools.provenance import PACKAGE

    cache = ROOT / "vendor/transformers/src/transformers/cache_utils.py"
    patch = PACKAGE / "integration/cache_impl.py.inc"
    for name in ["jointkv", "torch", "transformers", "bitsandbytes", "pyyaml"]:
        try:
            print(name, importlib.metadata.version(name))
        except importlib.metadata.PackageNotFoundError:
            print(name, "missing")
    print(
        "transformers patch:",
        "matches"
        if cache.is_file() and cache.read_bytes().endswith(patch.read_bytes())
        else "missing or out of date",
    )
    print("models:", ", ".join(settings("models.yaml")["models"]))


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="jointkv")
    commands = parser.add_subparsers(dest="command", required=True)
    for key, (_, description) in COMMANDS.items():
        commands.add_parser(key, help=description)
    commands.add_parser("doctor", help="Show dependency and patch status")
    commands.add_parser("list", help="List local model aliases and experiment groups")
    commands.add_parser("validate", help="Resolve run options without loading a model")
    ext = commands.add_parser("extend", help="Run the 14B budget, ablation and migration study")
    for name in ["context", "batch", "output", "repeats"]:
        ext.add_argument(name, type=int)
    ext.add_argument("action", nargs="?", choices=["prepare", "verify", "resume"])
    profile = commands.add_parser("profile", help="Collect Nsight traces in the project workspace")
    profile.add_argument("study", choices=["rd11", "decode"])
    profile.add_argument("cases", nargs="*")
    analyze = commands.add_parser("analyze", help="Regenerate derived reports from existing data")
    analyze.add_argument("study", choices=["rd11", "extension", "decode"])
    if args and args[0] in ("run", "validate"):
        if args[0] == "validate":
            from dataclasses import asdict

            print(json.dumps(asdict(parse_args(args[1:])), indent=2))
            return
        from .experiments.benchmark import main as benchmark

        return benchmark(args[1:])

    def call(module, *rest):
        subprocess.run([sys.executable, "-m", "jointkv." + module, *rest], check=True)

    if args and args[0] in COMMANDS:
        return call(COMMANDS[args[0]][0], *args[1:])
    opts = parser.parse_args(args)
    if opts.command == "doctor":
        doctor()
    elif opts.command == "list":
        print(json.dumps(settings("models.yaml")["models"], indent=2))
        print(
            "1 residency | 2 prefetch | 3 placement | 4 budgets | 5 workloads | 6 ablation | 7 correctness"
        )
    elif opts.command == "extend":
        call("experiments.extend", *args[1:])
    elif opts.command == "profile":
        if opts.study == "rd11":
            call("workflows.run_rd11", *opts.cases)
        else:
            subprocess.run(
                ["bash", str(ROOT / "src/jointkv/profiling/run.sh"), *opts.cases], check=True
            )
    elif opts.command == "analyze":
        for module in {
            "rd11": [
                "analysis.rd11",
                "analysis.rd11_report",
                "analysis.rd11_detail",
                "analysis.rd11_notes",
            ],
            "extension": ["analysis.extension"],
            "decode": ["profiling.analyze"],
        }[opts.study]:
            call(module)
