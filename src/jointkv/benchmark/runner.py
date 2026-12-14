"""Sequential, single-model runner. Inference imports stay out of planning and analysis."""

import datetime
import gc
import random
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import torch

from jointkv import JointKVCache
from jointkv.config import BenchmarkConfig
from jointkv.data.prompts import prompt
from jointkv.runtime.cache import make_cache
from jointkv.runtime.measurement import measure
from jointkv.runtime.model import load_model

from .plans import calibration_jobs, evaluation_jobs, layer_bytes
from .results import ResultWriter


def cleanup(cache):
    if cache is not None:
        if hasattr(cache, "controller"):
            cache.controller.close()
        if isinstance(cache, JointKVCache):
            cache.synchronize()
    gc.collect()
    torch.cuda.empty_cache()


class BenchmarkRunner:
    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self.save = ResultWriter(config, Path(__file__))
        torch.cuda.set_per_process_memory_fraction(config.total_budget / 16384)
        self.model, self.tokenizer = load_model(config.model)
        self.base_memory = torch.cuda.memory_allocated()
        self.seeds = {}

    def get_seed(self, ids, split):
        if not self.config.decode_only:
            return None
        if split not in self.seeds:
            from jointkv.runtime.seed import prefill_seed

            self.seeds[split] = prefill_seed(self.model, ids)
        return self.seeds[split]

    def execute(self, method, config, split, rep, output=None):
        a, model, tok, base_memory = self.config, self.model, self.tokenizer, self.base_memory
        cache = None
        row = dict(
            model=a.model,
            context=a.context,
            batch=a.batch,
            kv_budget_mib=a.budget,
            total_budget_mib=a.total_budget,
            method=method,
            configuration=asdict(config),
            trial_started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            split=split,
            repeat=rep,
            base_allocated_mib=base_memory / 2**20,
        )
        try:
            cfg = model.config
            full_kv = cfg.num_hidden_layers * layer_bytes(
                cfg, a.batch, a.context + (output or a.output)
            )
            if method == "hf" and full_kv > 8 * 2**30:
                raise ValueError("HF host KV exceeds 8 GiB admission budget")
            ids, docs = prompt(tok, a.context, a.batch, split, a.document_index, a.dataset)
            row["document_ids"] = docs
            cache = make_cache(
                model, method, asdict(config), a.context, output or a.output, a.batch, a.budget
            )
            if method == "gpu":
                if full_kv > a.budget * 2**20:
                    raise ValueError("GPU-resident cache exceeds KV budget")
            metrics, _, _ = measure(
                model,
                ids,
                cache,
                output or a.output,
                profile=a.profile,
                adaptive=method in ["jointkv", "adaptive_d"],
                seed=self.get_seed(ids, split),
            )
            row.update(metrics)
            row["status"] = "ok"
            if metrics["peak_allocated_mib"] > a.total_budget:
                row["status"] = "total_budget_exceeded"
            # Allocator delta includes workspace and is a conservative additional check.
            row["peak_delta_mib"] = metrics["peak_allocated_mib"] - base_memory / 2**20
            if row["peak_delta_mib"] > a.budget:
                row["status"] = "kv_plus_workspace_budget_exceeded"
        except torch.cuda.OutOfMemoryError as e:
            row.update(status="oom", error=str(e))
        except Exception as e:
            row.update(
                status="infeasible" if isinstance(e, ValueError) else "error",
                error=str(e),
                traceback=traceback.format_exc(),
            )
        finally:
            cleanup(cache)
            cache = None
            gc.collect()
            torch.cuda.empty_cache()
        row["trial_finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        return row

    def run(self):
        a, model, tok = self.config, self.model, self.tokenizer
        save, execute = self.save, self.execute
        if a.mode == "correctness":
            from .correctness import verify

            return verify(a, model, tok, self.get_seed, save, cleanup)

        if a.mode == "calibrate":
            jobs = calibration_jobs(a, model.config)
            split = "calibration"
        else:
            jobs = evaluation_jobs(a, model.config, save)
            split = "test"
        if a.split:
            split = a.split
        if a.methods:
            jobs = [(m, c) for m, c in jobs if m in a.methods]
        # One excluded full-context warmup per configuration; independent fresh caches.
        start = time.monotonic()
        random.Random(20261212).shuffle(jobs)
        valid = []
        for method, c in jobs:
            print("WARMUP", method, asdict(c), flush=True)
            warm = execute(method, c, split, -1, output=min(a.output, 8))
            if warm["status"] != "ok":
                warm["repeat"] = 0
                save(warm)
                continue
            valid.append((method, c))
        trials = [(m, c, r) for m, c in valid for r in range(a.repeats)]
        random.Random(20261213).shuffle(trials)
        for method, c, rep in trials:
            if time.monotonic() - start > a.time_limit:
                save(dict(status="time_budget_reached", remaining_jobs=True))
                return
            save(execute(method, c, split, rep))
