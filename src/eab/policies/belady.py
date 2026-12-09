"""Clairvoyant replacement under Paged Experts' constraints: the cache-side upper reference.

Same slots and waves as ``PagedLRU``'s host path: K slots per layer starting with experts
0..K-1, a step's distinct experts ordered resident-first in waves of at most K, every missing
expert paged into a slot (no bypass). Only the victim differs: the resident expert outside the
current wave whose next use is farthest in the future (Belady's MIN), using the routes of the
actual schedule (ECB ``visibility: oracle``). An expert used by an earlier wave of the step
counts as used now, as in the LRU host path.

MIN is optimal for demand paging of a single access per step; with several experts per step
and waves it is a strong reference rather than a proven optimum.
"""

import bisect
import heapq
from collections import defaultdict

from expertcache.api import Action, CachePlan, CachePolicy

NEVER = float("inf")


class LayerBelady:
    """One layer: ``future[e]`` is the ascending list of steps at which expert e is used."""

    def __init__(self, num_slots, future):
        self.num_slots = num_slots
        self.future = future
        self.resident = set(range(num_slots))
        self.next_use = {}
        self.heap = []  # (-next_use, expert), lazily invalidated
        for e in self.resident:
            self._touch(e, -1)

    def _next(self, e, now):
        steps = self.future.get(e)
        if not steps:
            return NEVER
        i = bisect.bisect_right(steps, now)
        return steps[i] if i < len(steps) else NEVER

    def _touch(self, e, now):
        n = self._next(e, now)
        self.next_use[e] = n
        heapq.heappush(self.heap, (-n, e))

    def _victim(self, protected):
        skipped, victim = [], None
        while self.heap:
            neg, e = heapq.heappop(self.heap)
            if e not in self.resident or self.next_use.get(e) != -neg:
                continue  # stale entry
            if e in protected:
                skipped.append((neg, e))
                continue
            victim = e
            break
        for item in skipped:
            heapq.heappush(self.heap, item)
        return victim

    def step(self, now, distinct):
        k = self.num_slots
        ordered = [e for e in distinct if e in self.resident] + [e for e in distinct if e not in self.resident]
        waves = [ordered[i : i + k] for i in range(0, len(ordered), k)] or [[]]
        swaps = []
        for wave in waves:
            protected = set(wave)
            for e in wave:
                if e in self.resident:
                    self._touch(e, now)
            for e in wave:
                if e not in self.resident:
                    v = self._victim(protected)
                    self.resident.remove(v)
                    self.next_use.pop(v, None)
                    self.resident.add(e)
                    self._touch(e, now)
                    swaps.append((v, e))
        return len(waves), swaps


class BeladyPaged(CachePolicy):
    """Use with ``allocation: fixed_per_layer`` (quota ``num_slots``) and ``visibility: oracle``."""

    def __init__(self, num_slots: int):
        self.num_slots = num_slots
        self.layers = {}
        self.layer_steps = self.multi_wave_layer_steps = 0

    def on_initialize(self, ctx, profile):
        if profile is not None or ctx.cache.resident:
            raise ValueError("BeladyPaged starts like Paged Experts: empty cache, no profile")
        if any(ctx.cache.layer_capacity.get(l) != self.num_slots for l in ctx.valid_layers):
            raise ValueError("every layer quota must equal num_slots")
        return CachePlan(tuple(Action("load", (l, e), reason="initialization")
                               for l in ctx.valid_layers for e in range(self.num_slots)))

    def on_run_start(self, ctx):
        if ctx.oracle is None:
            raise ValueError("BeladyPaged needs visibility: oracle")
        future = {l: defaultdict(list) for l in ctx.valid_layers}
        for batch in ctx.oracle.batches():
            f, s = future[batch.layer_id], batch.step.step_id
            for e in {e for row in batch.expert_ids for e in row}:
                f[e].append(s)  # batches come in step order, so each list is ascending
        self.layers = {l: LayerBelady(self.num_slots, dict(future[l])) for l in ctx.valid_layers}
        return CachePlan()

    def on_routes_ready(self, ctx, routes, probe):
        distinct = sorted({e for row in routes.expert_ids for e in row})
        n, swaps = self.layers[routes.layer_id].step(routes.step.step_id, distinct)
        self.layer_steps += 1
        self.multi_wave_layer_steps += n > 1
        actions = []
        for victim, expert in swaps:
            actions.append(Action("evict", (routes.layer_id, victim), reason="belady"))
            actions.append(Action("load", (routes.layer_id, expert), reason="demand"))
        return CachePlan(tuple(actions))

    def metadata(self):
        return {"variant": "belady_min_paged_waves_no_bypass", "num_slots": self.num_slots,
                "layer_steps": self.layer_steps, "multi_wave_layer_steps": self.multi_wave_layer_steps}
