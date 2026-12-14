from transformers import DynamicCache

from jointkv import Configuration, JointKVCache
from jointkv.baselines.huggingface import CountedHFCache


def make_cache(model, method, configuration, context, output, batch, budget):
    if method == "gpu":
        cache = DynamicCache(config=model.config)
        cache.h2d_bytes = cache.d2h_bytes = 0
        return cache
    if method == "hf":
        return CountedHFCache(config=model.config)
    c = Configuration(**configuration)
    return JointKVCache(
        model.config,
        memory_budget_mb=budget,
        resident_layers=c.layers(model.config.num_hidden_layers),
        prefetch_distance=c.distance,
        max_cache_len=context + output,
        batch_size=batch,
    )
