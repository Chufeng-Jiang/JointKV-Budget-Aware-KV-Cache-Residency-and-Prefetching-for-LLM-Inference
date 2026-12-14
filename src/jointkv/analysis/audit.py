"""Check dataset separation and recorded calibration/test provenance."""


def main():
    import json
    from pathlib import Path

    def read(p):
        return [json.loads(x) for x in Path(p).read_text().split("\n") if x.strip()]

    datasets = {}
    for p in [
        Path("datasets") / name for name in ["longbench.jsonl", "pg19.jsonl", "sharegpt.jsonl"]
    ]:
        rs = read(p)
        if not rs or not all("id" in r and "split" in r for r in rs):
            continue
        splits = {}
        for r in rs:
            splits.setdefault(r["split"], set()).add(r["id"])
        cal = splits.get("calibration", set())
        test = splits.get("test", set())
        datasets[str(p)] = {
            "counts": {k: len(v) for k, v in splits.items()},
            "disjoint": not bool(cal & test),
            "index": {r["id"]: r["split"] for r in rs},
        }
    violations = []
    checked = 0
    patterns = [
        "pilot-calibration-*.jsonl",
        "pilot-evaluation-*.jsonl",
        "pilot-budget-*.jsonl",
        "pilot-pg19.jsonl",
        "recovery-calibration-*.jsonl",
        "recovery-evaluation-*.jsonl",
        "recheck-calibration-*.jsonl",
        "recheck-evaluation-*.jsonl",
        "supp-calibration-*.jsonl",
        "supp-evaluation-*.jsonl",
        "supp-budget-2048.jsonl",
        "supp-output-128.jsonl",
        "supp-sharegpt.jsonl",
        "supp-end-to-end.jsonl",
        "serial-evaluation.jsonl",
    ]
    for file in sorted({p for pattern in patterns for p in Path("results").glob(pattern)}):
        if file.name == "supp-calibration-merged.jsonl":
            continue
        for r in read(file):
            if r.get("split") not in ["calibration", "test"] or "document_ids" not in r:
                continue
            dataset = r.get("dataset", "datasets/longbench.jsonl")
            for doc in r["document_ids"]:
                checked += 1
                actual = datasets.get(dataset, {}).get("index", {}).get(doc)
                if actual != r["split"]:
                    violations.append(
                        {
                            "file": str(file),
                            "document": doc,
                            "declared": r["split"],
                            "actual": actual,
                        }
                    )
    report = {
        "datasets": {p: {k: v for k, v in d.items() if k != "index"} for p, d in datasets.items()},
        "checked_document_references": checked,
        "violations": violations,
        "passed": not violations and all(d["disjoint"] for d in datasets.values()),
    }
    Path("results/data-integrity.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise RuntimeError("Dataset provenance audit failed")


if __name__ == "__main__":
    main()
