import time

import torch

from jointkv.cache.residency import planned_bytes
from jointkv.policy import EWMAPrefetch


class AdaptiveController:
    """Token-boundary EWMA distance adjustment; residency fixed per request."""

    def __init__(self, model, cache):
        self.cache = cache
        cache.controller = self
        self.ewma = EWMAPrefetch()
        # The independently calibrated distance is a lower bound: an unvalidated
        # ratio heuristic must not discard a known useful overlap window.
        self.calibrated_floor = cache.distance
        self.workspace_margin = (
            4 * model.config.hidden_size * model.config.intermediate_size
            if cache.batch_size > 1
            else 0
        )
        self.events = []
        self.starts = {}
        self.handles = []
        self.overhead_ms = 0.0
        self.history = []
        cache.profile_transfers = True
        cache.wait_events = []
        for i, layer in enumerate(model.model.layers):

            def before(module, args, index=i):
                e = torch.cuda.Event(enable_timing=True)
                e.record()
                self.starts[index] = e

            def after(module, args, out, index=i):
                e = torch.cuda.Event(enable_timing=True)
                e.record()
                self.events.append((self.starts[index], e))

            self.handles.extend(
                [layer.register_forward_pre_hook(before), layer.register_forward_hook(after)]
            )

    def step(self):
        # Caller has completed one CUDA-synchronized decode step.
        t = time.perf_counter()
        copies = [s.elapsed_time(e) for d, s, e in self.cache.transfer_events if d == "h2d"]
        elapsed = sum(s.elapsed_time(e) for s, e in self.events)
        waits = sum(s.elapsed_time(e) for s, e in self.cache.wait_events)
        if copies and self.events:
            self.ewma.observe(
                sum(copies) / len(copies), max(1e-6, (elapsed - waits) / len(self.events))
            )
            spare = (
                self.cache.budget
                - (len(self.cache.resident) + 3) * self.cache.layer_bytes
                - self.workspace_margin
            )
            new = max(
                self.calibrated_floor, self.ewma.distance(max(0, spare), self.cache.layer_bytes)
            )
            self.cache.distance = new
            self.cache.estimated_peak_bytes = max(
                self.cache.estimated_peak_bytes,
                planned_bytes(self.cache.n, len(self.cache.resident), new, self.cache.layer_bytes),
            )
            self.history.append(new)
        self.events.clear()
        self.cache.transfer_events.clear()
        self.cache.wait_events.clear()
        self.overhead_ms += (time.perf_counter() - t) * 1000

    def close(self):
        for h in self.handles:
            h.remove()
