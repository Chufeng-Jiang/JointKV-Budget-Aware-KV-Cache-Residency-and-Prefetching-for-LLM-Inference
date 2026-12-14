def main():
    import collections
    import json
    import statistics
    from pathlib import Path

    for p in sorted(Path("results").glob("pilot-*.jsonl")):
        rows = [json.loads(s) for s in p.read_text().splitlines()]
        rows = [r for r in rows if "configuration" in r]
        if not rows:
            continue
        statuses = collections.Counter(r.get("status") for r in rows)
        print(p.name, dict(statuses))
        if "evaluation" in p.name or "budget" in p.name or "pg19" in p.name:
            groups = collections.defaultdict(list)
            for r in rows:
                if r.get("status") == "ok":
                    groups[r["method"]].append(r["tpot_ms"])
            print(
                {
                    k: {"n": len(v), "median_tpot_ms": round(statistics.median(v), 2)}
                    for k, v in groups.items()
                }
            )
    events = Path("results/pilot-events.jsonl")
    if events.exists():
        last = json.loads(events.read_text().splitlines()[-1])
        print("Latest job:", last.get("job"), last["status"])


if __name__ == "__main__":
    main()
