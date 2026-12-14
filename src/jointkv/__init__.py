"""JointKV public API. Only inference requires a patched Transformers checkout."""

from .policy import Configuration, JointKVPolicy, placements

__all__ = ["Configuration", "JointKVPolicy", "placements", "JointKVCache"]


def __getattr__(name):
    if name == "JointKVCache":
        from transformers.cache_utils import JointKVCache

        return JointKVCache
    raise AttributeError(name)
