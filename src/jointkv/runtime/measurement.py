import datetime
import gc
import time

import numpy as np
import psutil
import torch

from jointkv import JointKVCache

from .model import forward


@torch.inference_mode()
def measure(
    model,
    ids,
    cache,
    output=128,
    chunk=512,
    capture=False,
    forced=None,
    profile=False,
    adaptive=False,
    seed=None,
    on_step=None,
):
    initial_logits = None
    if seed is not None:
        from .seed import restore

        initial_logits = restore(cache, seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    if isinstance(cache, JointKVCache):
        cache.profile_transfers = profile
    start = time.perf_counter()
    logits = initial_logits
    if seed is None:
        for offset in range(0, ids.shape[1], chunk):
            logits = forward(model, ids[:, offset : offset + chunk], cache)
    token = logits.argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    ttft = (time.perf_counter() - start) * 1000 if seed is None else None
    initial_h2d = getattr(cache, "h2d_bytes", 0)
    initial_d2h = getattr(cache, "d2h_bytes", 0)
    collected = [logits.float().cpu()] if capture else []
    tokens = [token.cpu()]
    latency = []
    controller = None
    if adaptive and len(cache.resident) < cache.n:
        from .adaptive import AdaptiveController

        cache.transfer_events.clear()
        controller = AdaptiveController(model, cache)
    decode_started_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    for step in range(output - 1):
        if forced is not None:
            token = forced[step].to("cuda")
        t = time.perf_counter()
        if on_step is not None:
            on_step(step, cache)
        logits = forward(model, token, cache)
        token = logits.argmax(-1, keepdim=True)
        torch.cuda.synchronize()
        if controller:
            controller.step()
        latency.append((time.perf_counter() - t) * 1000)
        tokens.append(token.cpu())
        if capture:
            collected.append(logits.float().cpu())
    generation_wall_ms = (time.perf_counter() - start) * 1000
    decode_finished_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    result = dict(
        generation_wall_ms=generation_wall_ms,
        end_to_end_tokens_s=ids.shape[0] * output * 1000 / generation_wall_ms
        if seed is None
        else None,
        decode_started_utc=decode_started_utc,
        decode_finished_utc=decode_finished_utc,
        measurement_scope="decode_only_restored_real_kv" if seed is not None else "end_to_end",
        hf_seed_prefill_ms=seed["hf_seed_prefill_ms"] if seed is not None else None,
        ttft_ms=ttft,
        tpot_ms=float(np.mean(latency)),
        p50_token_ms=float(np.percentile(latency, 50)),
        p95_token_ms=float(np.percentile(latency, 95)),
        decode_tokens_s=ids.shape[0] * 1000 / float(np.mean(latency)),
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        cpu_rss_mib=psutil.Process().memory_info().rss / 2**20,
        output_length=output,
        decode_steps=output - 1,
        output_ids=torch.cat(tokens, dim=1).tolist(),
        h2d_bytes=getattr(cache, "h2d_bytes", None),
        d2h_bytes=getattr(cache, "d2h_bytes", None),
        decode_h2d_bytes=(cache.h2d_bytes - initial_h2d) if hasattr(cache, "h2d_bytes") else None,
        decode_d2h_bytes=(cache.d2h_bytes - initial_d2h) if hasattr(cache, "h2d_bytes") else None,
        kv_bound_mib=getattr(cache, "estimated_peak_bytes", 0) / 2**20
        if isinstance(cache, JointKVCache)
        else None,
    )
    if controller:
        controller.close()
        result.update(
            policy_overhead_ms=controller.overhead_ms, distance_history=controller.history
        )
    if profile and not adaptive and isinstance(cache, JointKVCache):
        result.update(cache.transfer_ms())
    return result, collected, tokens


def release(cache):
    if isinstance(cache, JointKVCache):
        cache.synchronize()
    del cache
    gc.collect()
    torch.cuda.empty_cache()
