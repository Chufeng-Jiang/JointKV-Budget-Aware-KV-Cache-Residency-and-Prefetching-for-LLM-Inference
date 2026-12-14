def main():
    import datetime
    import gc
    import hashlib
    import json
    import random
    import sys
    import time
    from dataclasses import asdict
    from pathlib import Path

    import torch
    from transformers import DynamicCache

    from jointkv import JointKVCache
    from jointkv.config import model_path
    from jointkv.data.prompts import prompt
    from jointkv.policy import Configuration
    from jointkv.runtime.cache import make_cache
    from jointkv.runtime.measurement import measure
    from jointkv.runtime.model import forward, load_model

    root = Path("results/extension")
    root.mkdir(exist_ok=True)
    model = model_path("qwen14b")
    ctx, b = map(int, sys.argv[1:3])
    dataset = "datasets/pg19.jsonl" if ctx >= 16384 else "datasets/longbench.jsonl"
    torch.cuda.set_per_process_memory_fraction(0.75)
    m, tok = load_model(model)
    base = torch.cuda.memory_allocated() / 2**20

    def clean():
        gc.collect()
        torch.cuda.empty_cache()

    def now():
        return datetime.datetime.now(datetime.timezone.utc).isoformat()

    @torch.inference_mode()
    def prepare(split):
        ids, docs = prompt(tok, ctx, b, split, data_file=dataset)
        path = root / f"{ctx}-{b}-{split}.pt"
        if path.exists():
            seed = torch.load(path, weights_only=True, map_location="cpu")
            assert seed["docs"] == docs
            return ids, docs, seed
        print(now(), "prefill", ctx, b, split, flush=True)
        cache = (
            DynamicCache(config=m.config)
            if ctx * b <= 8192
            else JointKVCache(m.config, 2048, (), 1, ctx + 128, b)
        )
        start = time.perf_counter()
        for j in range(0, ctx, 512):
            logits = forward(m, ids[:, j : j + 512], cache)
        torch.cuda.synchronize()
        seed = dict(
            states=[
                tuple(x.to("cpu", copy=True) for x in (l.keys, l.values)) for l in cache.layers
            ],
            logits=logits.cpu(),
            docs=docs,
            hf_seed_prefill_ms=None,
            seed_ms=1000 * (time.perf_counter() - start),
        )
        torch.save(seed, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        return ids, docs, seed

    if "prepare" in sys.argv:
        for split in ["calibration", "test"]:
            prepare(split)
            clean()
        sys.exit()

    from jointkv.runtime.seed import restore

    layers = m.config.num_hidden_layers
    C = Configuration
    out = int(sys.argv[3])
    reps = int(sys.argv[4])
    folder = root / f"{ctx}-{b}-{out}"
    folder.mkdir(exist_ok=True)

    def save(name, row):
        with (folder / (name + ".jsonl")).open("a") as f:
            f.write(json.dumps(row) + "\n")

    def hashes(cache):
        return [
            hashlib.sha256(x.cpu().contiguous().numpy().tobytes()).hexdigest()
            for l in cache.layers
            for x in (l.keys, l.values)
        ]

    def run(method, c, budget, n, callback=None, capture=False, forced=None):
        cache = make_cache(m, method, asdict(c), ctx, n, b, budget)
        try:
            metrics, logits, tokens = measure(
                m,
                ids,
                cache,
                n,
                seed=seed,
                adaptive=method in ["RDP", "RD", "D", "moving"],
                on_step=callback,
                capture=capture,
                forced=forced,
            )
            delta = metrics["peak_allocated_mib"] - base
            metrics.update(
                status="ok" if delta <= budget else "over_budget",
                peak_delta_mib=delta,
                configuration=asdict(c),
                model=model,
                context=ctx,
                batch=b,
                document_ids=docs,
                split=split,
                dataset=dataset,
                kv_budget_mib=budget,
                method=method,
            )
            return metrics, logits, tokens, hashes(cache) if capture else None
        finally:
            if hasattr(cache, "controller"):
                cache.controller.close()
            if isinstance(cache, JointKVCache):
                cache.synchronize()
            del cache

    def verify():
        ref, l, t, h = run("gpu" if ctx * b <= 8192 else "custom", C(0, 0), 4096, 6, capture=True)
        moves = []

        def change(i, k):
            if i in (1, 2, 3):
                target = {
                    1: C(2 / layers, 1),
                    2: C(4 / layers, 2, "back"),
                    3: C(4 / layers, 1, "front"),
                }[i]
                moves.append(
                    k.reconfigure(target.layers(layers), target.distance, 1024 if i == 1 else 2048)
                )

        r, x, y, z = run("moving", C(4 / layers, 2), 2048, 6, change, True, t)
        err = torch.cat([(u - v).abs() for u, v in zip(l, x)])
        r.update(
            moves=moves,
            reference=ref["method"],
            max_abs=err.max().item(),
            mean_abs=err.mean().item(),
            kv_equal=h == z,
            tokens_equal=ref["output_ids"] == r["output_ids"],
        )
        save("verify", r)
        assert r["kv_equal"] and r["tokens_equal"] and r["max_abs"] <= 0.001
        print(now(), "verified", ctx, b, flush=True)

    split = "test"
    ids, docs, seed = prepare(split)
    verify()
    del seed
    clean()
    if "verify" in sys.argv:
        sys.exit()

    from jointkv.benchmark.extension import ExtensionGrid, ablation_policy, migration_bandwidth

    grid = ExtensionGrid.for_request(m.config, ctx, b, out)
    budgets, focus, size, margin = grid.budgets, grid.focus, grid.size, grid.margin
    count = grid.count
    r = count(focus, 1)
    configs = grid.candidates()
    split = "calibration"
    resume = "resume" in sys.argv
    if not resume:
        ids, docs, seed = prepare(split)
    rng = random.Random(777)
    cal = []

    def attempt(method, c, B, n, rep, callback=None):
        try:
            row = run(method, c, B, n, callback)[0]
        except (ValueError, RuntimeError) as exc:
            row = dict(
                method=method,
                configuration=asdict(c),
                kv_budget_mib=B,
                status="oom" if "out of memory" in str(exc).lower() else "error",
                error=str(exc),
            )
        row["repeat"] = rep
        return row

    order = sorted(configs, key=str)
    for rep in [-1, 0, 1]:
        rng.shuffle(order)
        if resume:
            continue
        for c in order:
            row = attempt("custom", c, 4096, 3 if rep == -1 else 5, rep)
            save("cal", row)
            if rep >= 0:
                cal.append(row)
            clean()
    if resume:
        cal = [
            json.loads(x)
            for x in (folder / "cal.jsonl").read_text().splitlines()
            if json.loads(x)["repeat"] >= 0
        ]
    else:
        del seed
    print(now(), "calibrated", flush=True)
    clean()
    split = "test"
    ids, docs, seed = prepare(split)
    assert not set(docs) & {doc for row in cal for doc in row.get("document_ids", [])}

    def select(B, mode="RDP", current=None, horizon=1, bw=None):
        return ablation_policy(cal, mode).select(
            model, ctx, b, B * 2**20, layers, size, current, horizon, bw
        )

    jobs = {}

    def add(label, B, c, kind):
        jobs.setdefault((kind, c, B if kind in ["RDP", "RD", "D", "moving"] else 4096), []).append(
            [label, B]
        )

    add("HF", 4096, C(0, 1), "hf")
    for B in budgets:
        try:
            add("JointKV", B, select(B), "RDP")
        except ValueError:
            save("skip", dict(budget=B, reason="no feasible calibrated configuration"))
        c = C(min(count(B, 1), layers // 2) / layers, 1)
        if c.bytes(layers, size) + margin <= B * 2**20:
            add("fixed", B, c, "fixed")
    for mode in ["R", "D", "RD"]:
        try:
            add(mode, focus, select(focus, mode), mode)
        except ValueError:
            save("skip", dict(method=mode, budget=focus, reason="infeasible"))
    low = focus
    high = focus * 2
    for p in ["front", "back", "grouped", "uniform"]:
        if (ctx, b) == (8192, 1):
            add(p, focus, C(r / layers, 1, p), "fixed")
    # Calibrate migration bandwidth on the held-out prefill, independent of timing trials.

    try:
        lo, hi = select(low), select(high)
        if lo != hi:
            if resume:
                moves = json.loads((folder / "migration_cal.jsonl").read_text().splitlines()[0])[
                    "moves"
                ]
                bw = migration_bandwidth(moves)
                if bw:
                    add("moving", high, hi, "moving")
            else:
                del seed
                clean()
                split = "calibration"
                ids, docs, seed = prepare(split)
                k = make_cache(m, "custom", asdict(hi), ctx, out, b, high)
                restore(k, seed)
                moves = [
                    k.reconfigure(c.layers(layers), c.distance, B)
                    for c, B in [(lo, low), (hi, high)] * 2
                ]
                save("migration_cal", dict(moves=moves, docs=docs))
                bw = migration_bandwidth(moves)
                del k, seed
                clean()
                split = "test"
                ids, docs, seed = prepare(split)
                if bw:
                    add("moving", high, hi, "moving")
    except ValueError:
        pass

    def trial(job, rep):
        method, c, B = job
        moves = []
        current = c
        phases = []
        n = 3 if rep < 0 else out

        def update(i, k):
            nonlocal current
            if i not in [n // 3, 2 * n // 3]:
                return
            phases.append(
                (
                    k.budget / 2**20,
                    torch.cuda.max_memory_allocated() / 2**20 - base,
                    torch.cuda.max_memory_reserved() / 2**20,
                )
            )
            start = time.perf_counter()
            target = low if i == n // 3 else high
            new = select(
                target,
                current=current,
                horizon=max(1, n // 3 if target == low else n - 1 - i),
                bw=bw,
            )
            ms = 1000 * (time.perf_counter() - start)
            data = k.reconfigure(new.layers(layers), new.distance, target)
            migration_peak = torch.cuda.max_memory_allocated() / 2**20 - base
            reserved_peak = torch.cuda.max_memory_reserved() / 2**20
            torch.cuda.reset_peak_memory_stats()
            moves.append(
                dict(
                    migration_inclusive_peak=migration_peak,
                    reserved_peak=reserved_peak,
                    step=i,
                    target=target,
                    choice=asdict(new),
                    decision_ms=ms,
                    **data,
                )
            )
            current = new

        row = attempt(method, c, B, n, rep, update if method == "moving" else None)
        if moves and "peak_delta_mib" in row:
            phases.append((moves[-1]["target"], row["peak_delta_mib"], row["peak_reserved_mib"]))
            row["phases"] = phases
            row["peak_delta_mib"] = max(
                [x[1] for x in phases] + [x["migration_inclusive_peak"] for x in moves]
            )
            row["peak_allocated_mib"] = row["peak_delta_mib"] + base
            row["peak_reserved_mib"] = max(
                [x[2] for x in phases] + [x["reserved_peak"] for x in moves]
            )
            if any(peak > limit for limit, peak, _ in phases) or row["peak_delta_mib"] > B:
                row["status"] = "over_budget"
        row.update(labels=jobs[job], moves=moves, resumed=resume)
        save("eval", row)
        print(now(), rep, jobs[job], row["status"], round(row.get("tpot_ms", 0), 2), flush=True)
        clean()

    if out >= 128:
        # Prioritize long generation at the focal budget; the complete grid is short decode.
        jobs = {
            j: labels
            for j, labels in jobs.items()
            if any(
                label in ("HF", "moving") or (label in ("JointKV", "fixed") and limit == focus)
                for label, limit in labels
            )
        }
    order = list(jobs)
    seen = set()
    if resume:
        for line in (folder / "eval.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["repeat"] >= 0:
                seen.add((row["repeat"], row["method"]))
        assert len(order) == len(set(j[0] for j in order))
    for rep in range(-1, reps):
        rng.shuffle(order)
        for job in order:
            if (rep, job[0]) not in seen:
                trial(job, rep)
    if resume:
        (folder / "done").touch()


if __name__ == "__main__":
    main()
