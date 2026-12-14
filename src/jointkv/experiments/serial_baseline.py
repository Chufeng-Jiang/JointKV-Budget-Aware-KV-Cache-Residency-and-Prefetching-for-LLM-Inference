def main():
    import datetime
    import gc
    import json
    from pathlib import Path

    import torch

    from jointkv import JointKVCache
    from jointkv.baselines.huggingface import CountedHFCache
    from jointkv.baselines.synchronous import SynchronousKVCache
    from jointkv.config import model_path
    from jointkv.data.prompts import prompt
    from jointkv.runtime.measurement import measure
    from jointkv.runtime.model import load_model
    from jointkv.runtime.seed import prefill_seed

    torch.cuda.set_per_process_memory_fraction(0.75)
    path = model_path("qwen14b")
    m, t = load_model(path)
    base = torch.cuda.memory_allocated() / 2**20
    ids, docs = prompt(t, 8192, 1, "test")
    seed = prefill_seed(m, ids)

    def cache(output):
        return SynchronousKVCache(
            m.config, memory_budget_mb=512, max_cache_len=8192 + output, batch_size=1
        )

    ref = CountedHFCache(m.config)
    _, logits, tokens = measure(m, ids, ref, output=8, capture=True, seed=seed)
    torch.cuda.synchronize()
    reference = [(l.keys.cpu().clone(), l.values.cpu().clone()) for l in ref.layers]
    del ref
    gc.collect()
    torch.cuda.empty_cache()
    c = cache(8)
    _, actual, chosen = measure(m, ids, c, output=8, capture=True, forced=tokens, seed=seed)
    c.synchronize()
    error = max((x - y).abs().max().item() for x, y in zip(logits, actual))
    kv = all(
        torch.equal(k, l.keys.cpu()) and torch.equal(v, l.values.cpu())
        for (k, v), l in zip(reference, c.layers)
    )
    agree = all(torch.equal(x, y) for x, y in zip(tokens, chosen))
    row = dict(
        model=path,
        method="serial",
        context=8192,
        batch=1,
        output_length=8,
        max_abs_logit_error=error,
        kv_cache_exact_equal=kv,
        greedy_token_agreement=float(agree),
        passed=error <= 1e-3 and kv and agree,
        status="ok",
    )
    Path("results/correctness-serial-14b-8k.jsonl").write_text(json.dumps(row) + "\n")
    if not row["passed"]:
        raise RuntimeError("Strict serial correctness failed")
    del c
    gc.collect()
    torch.cuda.empty_cache()
    c = JointKVCache(
        m.config,
        memory_budget_mb=512,
        resident_layers=__import__("jointkv.policy", fromlist=["placements"]).placements(
            48, 9, "uniform"
        ),
        prefetch_distance=2,
        max_cache_len=8200,
        batch_size=1,
    )
    _, actual, chosen = measure(
        m, ids, c, output=8, capture=True, forced=tokens, seed=seed, adaptive=True
    )
    c.synchronize()
    error = max((x - y).abs().max().item() for x, y in zip(logits, actual))
    kv = all(
        torch.equal(k, l.keys.cpu()) and torch.equal(v, l.values.cpu())
        for (k, v), l in zip(reference, c.layers)
    )
    agree = all(torch.equal(x, y) for x, y in zip(tokens, chosen))
    row.update(
        method="jointkv",
        max_abs_logit_error=error,
        kv_cache_exact_equal=kv,
        greedy_token_agreement=float(agree),
        passed=error <= 1e-3 and kv and agree,
    )
    Path("results/correctness-jointkv-14b-8k.jsonl").write_text(json.dumps(row) + "\n")
    if not row["passed"]:
        raise RuntimeError("JointKV long-context correctness failed")
    del c, reference, actual, logits, tokens, chosen
    gc.collect()
    torch.cuda.empty_cache()
    for rep in range(5):
        c = cache(32)
        stats, _, _ = measure(m, ids, c, output=32, seed=seed)
        stats.update(
            model=path,
            context=8192,
            batch=1,
            kv_budget_mib=512,
            total_budget_mib=12288,
            method="serial",
            configuration=dict(ratio=0.0, distance=0, placement="uniform"),
            repeat=rep,
            split="test",
            document_ids=docs,
            dataset="datasets/longbench.jsonl",
            base_allocated_mib=base,
            peak_delta_mib=stats["peak_allocated_mib"] - base,
            status="ok"
            if stats["peak_allocated_mib"] - base <= 512
            else "kv_plus_workspace_budget_exceeded",
            trial_finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            note="Strict compute-stream copies; supplementary sequential baseline, not interleaved with the main randomized trial",
        )
        with open("results/serial-evaluation.jsonl", "a") as f:
            f.write(json.dumps(stats) + "\n")
        print(rep, stats["status"], stats["tpot_ms"], flush=True)
        c.synchronize()
        del c
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
