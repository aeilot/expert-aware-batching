"""A direct replay of Paged Experts residency, without ECB's per-hook overhead.

Replacement is per layer, so each (policy, K, batch) run is a loop over layers and steps. The
schedule is ``ArrivalFIFOScheduler`` with every request ready at the start (the same as ECB's
FIFO), and the reference policies are the same classes the ECB plugins use
(``LayerResidency`` for SGLang's LRU, ``LayerBelady`` for the bounds). ``tests/test_fastsim.py``
checks that it reproduces ECB's page-in counts exactly.

Candidate policies (``ScoredLayer``) are written the way ``paged_experts_decide`` could hold them:
one priority value per slot (plus, for admission filters, one stamp per expert); a missing expert
takes the slot with the lowest priority among slots the step does not use, lowest slot on ties.
A step whose distinct experts exceed K runs in waves, resident experts first, as the host path.

A page-in is one host-to-device expert copy. A bypassed expert (copied for one step, never given a
slot) is a page-in too: the bytes still cross PCIe.
"""

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from expertcache.contracts import SchedulerConfig
from expertcache.data import Dataset
from expertcache.scheduler import select_requests

from eab.arrivals import ArrivalFIFOScheduler, all_at_once
from eab.policies.belady import LayerBelady
from eab.policies.paged_lru import LayerResidency


@dataclass
class Workload:
    """The evaluated requests' routes and the FIFO schedule over them."""

    routes: np.ndarray  # [request, token, valid layer, top_k], uint8
    steps: list  # per step: (request indices, token indices) as int arrays, in entry order
    requests: list = field(default_factory=list)  # request ids
    num_experts: int = 256

    @property
    def tokens(self):
        return int(sum(len(r) for r, _ in self.steps))


def load_workload(dataset_path, batch, *, seed=0, offset=20, max_requests=None, max_tokens=None, task=None,
                  layer_stride=1, exclude=()):
    """Shuffled (seed) requests, optionally of one ``task`` type, from ``offset`` on, at most
    ``max_requests``; every ``layer_stride``-th routed layer (replacement is per layer)."""
    ds = Dataset(dataset_path)
    cfg = SchedulerConfig(order="shuffled", seed=seed, batch_size=batch, max_tokens=max_tokens)
    reqs = list(select_requests(ds, cfg))
    if task is not None:
        reqs = [r for r in reqs if r.metadata.get("task_type") == task]
    if exclude:
        exclude = set(exclude)
        reqs = [r for r in reqs if r.request_id not in exclude]
    reqs = reqs[offset:]
    if max_requests:
        reqs = reqs[:max_requests]
    index = {r.request_id: i for i, r in enumerate(reqs)}
    t_max = max_tokens or max(r.token_count for r in reqs)
    layers = list(ds.spec.valid_layers)[::layer_stride]
    routes = np.stack([np.asarray(ds.arrays[r.request_id])[:t_max][:, layers, :] for r in reqs])
    steps = []
    for s in ArrivalFIFOScheduler(all_at_once(len(reqs))).steps(reqs, cfg):
        rows = s.step.rows
        steps.append((np.array([index[x.request_id] for x in rows], dtype=np.int64),
                      np.array([x.token_index for x in rows], dtype=np.int64)))
    return Workload(routes, steps, [r.request_id for r in reqs], ds.spec.num_experts)


# --- candidate policies ------------------------------------------------------------------------

class ScoredLayer:
    """One layer's K slots under a candidate policy.

    ``kind``:
      - ``lru``: priority = last-use step.
      - ``lfu``: priority = decayed use count with a half-life of ``half_life`` clock units (inf:
        plain LFU). Kept in log form, log2(count) + t / half_life, so no per-step decay pass is
        needed. Each step that uses an expert adds 1 (distinct experts, not routed entries).
        ``clock``: ``step`` (t = step index), ``usage`` (t grows by the step's distinct experts / K)
        or ``miss`` (t grows by the step's page-ins / K, i.e. cache turnovers).
      - ``slru``: segmented LRU; ``protected`` share of K holds experts hit again since entering.
    ``admit``:
      - ``always``: every missing expert takes a slot.
      - ``cold``: a new expert takes a slot at the lowest priority (LRU insertion, no bypass); it
        keeps it only if it is used again before the next eviction.
      - ``second``: bypass an expert on its first miss within ``window`` steps; admit it on the
        second (N3mezis' "page in on the second use, read from host the first time").
    """

    def __init__(self, num_experts, k, kind="lru", half_life=math.inf, protected=0.8, admit="always",
                 window=math.inf, clock="step"):
        if clock not in ("step", "usage", "miss"):
            raise ValueError(clock)
        self.k, self.kind, self.admit, self.clock = k, kind, admit, clock
        self.t = 0.0  # decay clock for lfu (see ``step``)
        self.half_life, self.window = half_life, window
        self.slot_expert = np.arange(k, dtype=np.int64)
        self.expert_slot = np.full(num_experts, -1, dtype=np.int64)
        self.expert_slot[:k] = np.arange(k)
        self.prio = np.zeros(k, dtype=np.float64)
        self.prot = np.zeros(k, dtype=bool)  # slru segment
        self.prot_cap = int(protected * k)
        self.seen = np.full(num_experts, -np.inf)  # last bypassed miss, for ``second``
        self.bypassed = 0

    def _use(self, s, now):
        if self.prio[s] == -math.inf and self.kind == "lfu" and not math.isfinite(self.half_life):
            self.prio[s] = 0.0  # cold-inserted under plain LFU: count from zero
        if self.kind == "lfu" and math.isfinite(self.half_life):
            t = self.t
            cur = 2.0 ** (self.prio[s] - t / self.half_life)
            self.prio[s] = math.log2(cur + 1.0) + t / self.half_life
        elif self.kind == "lfu":
            self.prio[s] += 1.0
        else:
            if self.kind == "slru" and not self.prot[s]:
                self.prot[s] = True
                if self.prot.sum() > self.prot_cap:  # demote the protected LRU slot
                    cand = np.where(self.prot)[0]
                    d = cand[np.argmin(self.prio[cand])]
                    self.prot[d] = False
            self.prio[s] = now

    def _insert_prio(self, now):
        if self.kind == "lfu":
            return self.t / self.half_life if math.isfinite(self.half_life) else 1.0
        return now

    def _victim(self, busy):
        if self.kind == "slru":
            ok = ~busy & ~self.prot
            if not ok.any():
                ok = ~busy
        else:
            ok = ~busy
        if not ok.any():
            return -1
        idx = np.where(ok)[0]
        return int(idx[np.argmin(self.prio[idx])])

    def step(self, now, entries):
        """``entries``: routed expert ids in entry order. Returns (page-ins, waves)."""
        distinct = list(dict.fromkeys(entries))
        # Decay clock: ``step`` counts steps; ``usage`` advances by the step's distinct experts / K;
        # ``miss`` advances by the previous steps' page-ins / K (cache turnovers).
        if self.clock == "step":
            self.t = float(now)
        elif self.clock == "usage":
            self.t += len(distinct) / self.k
        if len(distinct) <= self.k:
            waves = [distinct]
        else:  # host path: resident first, ascending id, waves of K
            d = sorted(distinct)
            ordered = [e for e in d if self.expert_slot[e] >= 0] + [e for e in d if self.expert_slot[e] < 0]
            waves = [ordered[i : i + self.k] for i in range(0, len(ordered), self.k)]
        loads = 0
        for wave in waves:
            busy = np.zeros(self.k, dtype=bool)
            for e in wave:
                s = self.expert_slot[e]
                if s >= 0:
                    busy[s] = True
                    self._use(s, now)
            for e in wave:
                if self.expert_slot[e] >= 0:
                    continue
                loads += 1
                first = self.seen[e] == -math.inf or now - self.seen[e] > self.window
                if self.admit == "second" and first:
                    self.seen[e] = now
                    self.bypassed += 1
                    continue
                v = self._victim(busy)
                if v < 0:  # every slot is used by this wave
                    self.bypassed += 1
                    continue
                self.expert_slot[self.slot_expert[v]] = -1
                self.slot_expert[v] = e
                self.expert_slot[e] = v
                busy[v] = True
                self.prot[v] = False
                if self.admit == "cold":
                    self.prio[v] = -math.inf  # next victim unless used again
                else:
                    self.prio[v] = self._insert_prio(now)
        if self.clock == "miss":
            self.t += loads / self.k
        return loads, len(waves)


# --- runner ------------------------------------------------------------------------------------

def layer_entries(w, li):
    """Per step, the layer's routed expert ids in entry order."""
    return [w.routes[r, t, li].ravel().tolist() for r, t in w.steps]


def make_layer(name, params, w, k, entries):
    if name == "lru":
        return LayerResidency(w.num_experts, k)
    if name in ("belady", "belady_bypass"):
        fut = defaultdict(list)
        for s, ent in enumerate(entries):
            for e in set(ent):
                fut[e].append(s)
        return LayerBelady(k, dict(fut))
    return ScoredLayer(w.num_experts, k, **params)


def run_layer(name, params, w, k, li):
    entries = layer_entries(w, li)
    layer = make_layer(name, params, w, k, entries)
    loads = waves_multi = 0
    for now, ent in enumerate(entries):
        if name == "lru":
            if params.get("graphs", True) and len(ent) <= k:
                n, swaps = layer.device_step(ent)
            else:
                n, swaps = layer.host_step(sorted(set(ent)))
            loads += len(swaps)
        elif name == "belady":
            n, swaps = layer.step(now, sorted(set(ent)))
            loads += len(swaps)
        elif name == "belady_bypass":
            swaps, bypassed = layer.step_bypass(now, sorted(set(ent)))
            n, loads = 1, loads + len(swaps) + len(bypassed)
        else:
            l, n = layer.step(now, ent)
            loads += l
        waves_multi += n > 1
    return loads, waves_multi


def run(name, params, w, k, layers=None):
    """Page-ins per output token summed over layers (all valid layers unless ``layers``)."""
    layers = range(w.routes.shape[2]) if layers is None else layers
    total = multi = 0
    for li in layers:
        l, m = run_layer(name, params, w, k, li)
        total, multi = total + l, multi + m
    return {"page_ins": total, "page_ins_per_token": total / w.tokens, "multi_wave_layer_steps": multi,
            "layers": len(layers)}
