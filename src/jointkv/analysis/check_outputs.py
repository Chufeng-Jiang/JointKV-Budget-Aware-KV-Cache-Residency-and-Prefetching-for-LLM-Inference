def main():
    import collections
    import json
    import sys
    from pathlib import Path

    groups = collections.defaultdict(list)
    for file in sys.argv[1:]:
        for line in Path(file).read_text().splitlines():
            r = json.loads(line)
            if r.get("status") != "ok" or r.get("split") != "test" or "output_ids" not in r:
                continue
            key = (
                r["model"],
                r["context"],
                r["batch"],
                r.get("dataset", "datasets/longbench.jsonl"),
                tuple(r["document_ids"]),
                r["output_length"],
            )
            groups[key].append(r)
    report = []
    for key, rows in groups.items():
        ref = next((r for r in rows if r["method"] == "hf"), rows[0])
        compared = [
            dict(
                method=r["method"],
                repeat=r["repeat"],
                budget=r["kv_budget_mib"],
                matches=r["output_ids"] == ref["output_ids"],
            )
            for r in rows
        ]
        report.append(
            dict(
                model=key[0],
                context=key[1],
                batch=key[2],
                dataset=key[3],
                output_length=key[5],
                reference_method=ref["method"],
                all_match=all(r["matches"] for r in compared),
                comparisons=compared,
            )
        )
    Path("results/output-agreement.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps([{k: v for k, v in r.items() if k != "comparisons"} for r in report], indent=2)
    )


if __name__ == "__main__":
    main()
