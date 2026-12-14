"""Restore exact KV states from a real model prefill for decode-only trials."""

import gc
import time

import psutil
import torch
from transformers import DynamicCache

from jointkv import JointKVCache
from jointkv.cache.residency import layer_bytes


@torch.inference_mode()
def prefill_seed(model, ids, chunk=512):
    # An unmodified HF offloaded cache bounds GPU use during seed creation.
    from .model import forward

    cfg = model.config
    kv_bytes = cfg.num_hidden_layers * layer_bytes(cfg, ids.shape[0], ids.shape[1])
    if 3 * kv_bytes > min(12 * 2**30, 0.8 * psutil.virtual_memory().available):
        raise ValueError(
            "Host admission rejected: prefill snapshot and restored cache exceed safe RAM budget"
        )
    cache = DynamicCache(config=model.config, offloading=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for offset in range(0, ids.shape[1], chunk):
        logits = forward(model, ids[:, offset : offset + chunk], cache)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) * 1000
    # Independent immutable pageable CPU copies; no randomly generated state.
    states = [(l.keys.cpu().clone(), l.values.cpu().clone()) for l in cache.layers]
    initial_logits = logits.cpu().clone()
    del cache, logits
    gc.collect()
    torch.cuda.empty_cache()
    return dict(states=states, logits=initial_logits, hf_seed_prefill_ms=elapsed)


@torch.inference_mode()
def restore(cache, seed):
    for i, (k, v) in enumerate(seed["states"]):
        l = cache.layers[i]
        l.is_initialized = True
        l.dtype = k.dtype
        l.device = torch.device("cuda:0")
        if isinstance(cache, JointKVCache):
            if i in cache.resident:
                l.keys = k.to("cuda")
                l.values = v.to("cuda")
            else:
                shape = list(k.shape)
                shape[-2] = cache.capacity
                bases = tuple(
                    torch.empty(shape, dtype=t.dtype, device="cpu", pin_memory=True).view(-1)
                    for t in (k, v)
                )
                views = tuple(b[: t.numel()].view(t.shape) for b, t in zip(bases, (k, v)))
                for dst, src in zip(views, (k, v)):
                    dst.copy_(src)
                cache.cpu[i] = bases
                l.keys, l.values = views
        elif cache.offloading:
            # Upstream offload() produces pageable CPU buffers, except prefetched layer 0.
            if i == 0:
                l.keys = k.to("cuda")
                l.values = v.to("cuda")
            else:
                l.keys = torch.empty_like(k, device="cpu", pin_memory=False).copy_(k)
                l.values = torch.empty_like(v, device="cpu", pin_memory=False).copy_(v)
        else:
            l.keys = k.to("cuda")
            l.values = v.to("cuda")
    torch.cuda.synchronize()
    return seed["logits"].to("cuda")
