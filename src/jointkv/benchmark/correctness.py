"""Compare logits, greedy choices and full KV states against the GPU reference."""

import gc
import traceback
from dataclasses import asdict

import torch
from transformers import DynamicCache

from jointkv import Configuration, JointKVCache
from jointkv.data.prompts import prompt
from jointkv.runtime.cache import make_cache
from jointkv.runtime.measurement import measure


def verify(a, model, tok, get_seed, save, cleanup):
    ids, docs = prompt(tok, a.context, a.batch, "test", a.document_index, a.dataset)
    ref = DynamicCache(config=model.config)
    metrics, logits, tokens = measure(model, ids, ref, output=a.output, capture=True)
    torch.cuda.synchronize()
    reference = [(l.keys.cpu(), l.values.cpu()) for l in ref.layers]
    del ref
    gc.collect()
    torch.cuda.empty_cache()
    variants = [("hf", Configuration(0, 1))]
    variants += [
        ("custom", Configuration(r, d, pl))
        for r, d, pl in [
            (0, 0, "front"),
            (0, 4, "front"),
            (0.5, 0, "uniform"),
            (0.5, 2, "front"),
            (0.5, 2, "back"),
            (0.5, 2, "uniform"),
            (0.5, 2, "grouped"),
            (1, 0, "uniform"),
        ]
    ]
    variants += [("jointkv", Configuration(0.5, 0)), ("adaptive_d", Configuration(0, 0))]
    for method, c in variants:
        cache = None
        try:
            cache = make_cache(model, method, asdict(c), a.context, a.output, a.batch, a.budget)
            m, actual, chosen = measure(
                model,
                ids,
                cache,
                output=a.output,
                capture=True,
                forced=tokens,
                adaptive=method in ["jointkv", "adaptive_d"],
                seed=get_seed(ids, "test"),
            )
            if isinstance(cache, JointKVCache):
                cache.synchronize()
            torch.cuda.synchronize()
            diffs = [(x - y).abs() for x, y in zip(logits, actual)]
            equal = all(
                torch.equal(k, l.keys.cpu()) and torch.equal(v, l.values.cpu())
                for (k, v), l in zip(reference, cache.layers)
            )
            row = dict(
                model=a.model,
                method=method,
                configuration=asdict(c),
                context=a.context,
                batch=a.batch,
                document_ids=docs,
                max_abs_logit_error=max(x.max().item() for x in diffs),
                mean_abs_logit_error=sum(x.mean().item() for x in diffs) / len(diffs),
                greedy_token_agreement=sum(torch.equal(x, y) for x, y in zip(tokens, chosen))
                / len(tokens),
                kv_cache_exact_equal=equal,
                status="ok",
            )
            row["passed"] = (
                row["max_abs_logit_error"] <= 1e-3 and row["greedy_token_agreement"] == 1 and equal
            )
            save(row)
        except Exception as e:
            save(
                dict(
                    method=method,
                    configuration=asdict(c),
                    status="error",
                    error=str(e),
                    traceback=traceback.format_exc(),
                )
            )
        finally:
            cleanup(cache)
            cache = None
            gc.collect()
            torch.cuda.empty_cache()
