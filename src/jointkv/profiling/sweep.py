"""Real model decode, fixed placement rule, no adaptive hooks."""


def main():
    import gc
    import json
    import os
    import random
    import sys
    import time
    from pathlib import Path

    import torch
    from transformers import DynamicCache

    from jointkv.data.prompts import prompt
    from jointkv.runtime.cache import make_cache
    from jointkv.runtime.model import forward, load_model
    from jointkv.runtime.seed import restore

    root = Path("results/rd11")
    name, kind = sys.argv[1:3]
    size, ctx, b = map(int, name.split("-")[:3])
    trace = kind == "trace"
    from jointkv.config import model_path, settings

    profile = settings("allocation.yaml")
    model = model_path(profile["models"][size])
    torch.cuda.set_per_process_memory_fraction(0.75)
    m, t = load_model(model)
    base = torch.cuda.memory_allocated() / 2**20
    budget = 1024 if b > 1 or ctx > 8192 else 512
    ids, docs = prompt(t, ctx, b, "test")
    n = m.config.num_hidden_layers

    @torch.inference_mode()
    def prepare():
        if size == 14:
            seed = torch.load(
                f"results/extension/{ctx}-{b}-test.pt", map_location="cpu", weights_only=True
            )
            assert seed["docs"] == docs
            return seed
        cache = DynamicCache(config=m.config)
        for j in range(0, ctx, 512):
            logits = forward(m, ids[:, j : j + 512], cache)
        return dict(
            states=[(l.keys.cpu(), l.values.cpu()) for l in cache.layers], logits=logits.cpu()
        )

    seed = prepare()
    pairs = [(profile["slots"] - d, d) for d in profile["distances"]] + [
        tuple(pair) for pair in profile["controls"]
    ]
    steps = profile[kind]["steps"]
    rng = random.Random(profile[kind]["seed"])
    reps = profile[kind]["repeats"]
    if "extra" in name:
        reps = 4 if trace else 7
    if "plateau" in name:
        reps = 5 if trace else 8

    @torch.inference_mode()
    def run(r, d, rep, length):
        gc.collect()
        torch.cuda.empty_cache()
        cache = make_cache(
            m, "custom", dict(ratio=r / n, distance=d, placement="uniform"), ctx, 32, b, budget
        )
        token = restore(cache, seed).argmax(-1, keepdim=True)
        torch.cuda.synchronize()
        if trace:
            cache.wait_events = []
        torch.cuda.reset_peak_memory_stats()
        label = f"rd11_{rep}_{r}_{d}"
        tokens = [token]
        ts = []
        start = time.time_ns()
        if trace:
            torch.cuda.nvtx.range_push(label)
        for i in range(length):
            if trace:
                torch.cuda.nvtx.range_push("step_" + str(i))
            before = time.perf_counter()
            token = forward(m, token, cache).argmax(-1, keepdim=True)
            torch.cuda.synchronize()
            ts.append(1000 * (time.perf_counter() - before))
            tokens.append(token)
            if trace:
                torch.cuda.nvtx.range_pop()
        if trace:
            torch.cuda.nvtx.range_pop()
        end = time.time_ns()
        peak = torch.cuda.max_memory_allocated() / 2**20
        row = dict(
            case=name,
            kind=kind,
            label=label,
            model=model,
            ctx=ctx,
            b=b,
            docs=docs,
            R=r,
            D=d,
            rep=rep,
            layers=sorted(cache.resident),
            budget=budget,
            steps=length,
            start=start,
            end=end,
            ms=ts,
            tpot=sum(ts) / length,
            peak=peak,
            delta=peak - base,
            reserved=torch.cuda.max_memory_reserved() / 2**20,
            h2d=cache.h2d_bytes,
            d2h=cache.d2h_bytes,
            ids=torch.cat(tokens, dim=1).tolist(),
        )
        if trace:
            row.update(
                wait_ms=sum(x.elapsed_time(y) for x, y in cache.wait_events) / length,
                wait_count=len(cache.wait_events),
            )
        cache.synchronize()
        if rep >= 0:
            with open(root / f"{name}-{kind}.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
                f.flush()
                os.fsync(f.fileno())
            print(name, kind, label, round(row["tpot"], 2), round(row["delta"], 1), flush=True)
        return row

    for r, d in pairs:
        run(r, d, -1, 2)
    if "plateau" in name:
        # Let clocks settle on the same real model, never lock hardware clocks.
        warm = time.monotonic()
        while time.monotonic() - warm < 150:
            run(9, 2, -1, 7)
    if trace:
        torch.cuda.cudart().cudaProfilerStart()
    for rep in range(reps):
        order = pairs.copy()
        rng.shuffle(order)
        for r, d in order:
            run(r, d, rep, steps)
    if trace:
        torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
