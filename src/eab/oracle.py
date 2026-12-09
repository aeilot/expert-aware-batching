"""Batching schedulers that read future routes: the M0 reference for what regrouping can save.

Both are clairvoyant greedy heuristics, not proven optima: they see every request's routes
in advance and the cache's current residency (``PagedLRU.resident_mask``), and pick
requests to minimize experts that are not resident. They score with bitmasks (one bit per
expert, per layer), the representation the RFC proposes for a real scheduler.

- ``SubBatchScheduler``: ``pool`` requests hold KV (admitted FIFO); each step decodes
  ``batch`` of them. ``round_robin`` decodes the ones that waited longest; ``oracle``
  greedily adds the request that adds the fewest non-resident experts to this step, and
  must include any request skipped ``max_skip`` steps in a row.
- ``AdmissionScheduler``: ``batch`` requests decode every step, as in SGLang. When a slot
  frees, ``fifo`` admits the oldest waiting request; ``oracle`` admits, among the
  ``window`` oldest, the one whose next ``horizon`` tokens add the fewest experts beyond
  what the running requests will use over that horizon and what is resident.

Requests are all ready at the start (a closed system); time is in decode steps.
"""

import itertools
import math

import numpy as np
from expertcache.api import Step, StepRow
from expertcache.scheduler import ScheduledStep


class RouteMasks:
    """Per request, ``[token, valid layer, word]`` uint64 bitmasks of the routed experts."""

    def __init__(self, dataset):
        self.dataset = dataset
        self.valid = list(dataset.spec.valid_layers)
        self.words = (dataset.spec.num_experts + 63) // 64
        self._cache = {}

    def get(self, request_id):
        m = self._cache.get(request_id)
        if m is None:
            a = np.asarray(self.dataset.arrays[request_id])[:, self.valid, :].astype(np.uint64)
            word, bit = a >> np.uint64(6), np.uint64(1) << (a & np.uint64(63))
            m = np.zeros(a.shape[:2] + (self.words,), dtype=np.uint64)
            for w in range(self.words):
                m[..., w] = np.bitwise_or.reduce(np.where(word == w, bit, np.uint64(0)), axis=-1)
            self._cache[request_id] = m
        return m


def misses(mask, resident):
    """Experts in ``mask`` (``[..., layer, word]``) not in ``resident``, summed per leading index."""
    return np.bitwise_count(mask & ~resident).sum(axis=(-2, -1), dtype=np.int64)


def _limit(r, config):
    return min(r.token_count, config.max_tokens or r.token_count)


def _pct(values, q):
    if not values:
        return 0.0
    v = sorted(values)
    return float(v[min(len(v) - 1, int(q * len(v)))])


class SubBatchScheduler:
    """See the module docstring. Beyond the one-step greedy Oracle:

    - ``horizon`` H: score a request by the experts of its next H tokens (window union)
      instead of its current token alone, favouring groups that keep using the same experts.
    - ``hold`` L: keep a chosen group for L steps before choosing again (time slicing; also
      for round robin), so experts paged in for the group are reused.
    - ``search``: ``greedy`` adds one request at a time; ``exhaustive`` scores every group
      (up to ``max_combos`` groups, else greedy).

    A choice is redone when the hold expires or a member finishes. ``max_skip`` counts steps.
    """

    def __init__(self, masks, policy, *, pool, batch, mode, max_skip=None, horizon=1, hold=1,
                 search="greedy", max_combos=1000):
        if mode not in ("round_robin", "oracle"):
            raise ValueError(mode)
        if mode == "oracle" and (max_skip is None or max_skip < 1):
            raise ValueError("oracle needs max_skip >= 1 so every request keeps progressing")
        if search not in ("greedy", "exhaustive") or horizon < 1 or hold < 1:
            raise ValueError("bad search, horizon or hold")
        self.masks, self.policy = masks, policy
        self.pool, self.batch, self.mode, self.max_skip = pool, batch, mode, max_skip
        self.horizon, self.hold, self.search, self.max_combos = horizon, hold, search, max_combos
        self.gaps, self.batch_sizes, self.decisions, self.exhaustive_decisions = [], [], 0, 0

    def _mask(self, a):
        m = self.masks.get(a["req"].request_id)
        if self.horizon == 1:
            return m[a["t"]]
        return np.bitwise_or.reduce(m[a["t"] : a["t"] + self.horizon], axis=0)

    def _choose(self, active):
        self.decisions += 1
        if len(active) <= self.batch:
            return list(active)
        # Longest-waiting first: round robin's order, and the tie-break for the oracle.
        order = sorted(active, key=lambda a: (a["last"], a["seq"]))
        if self.mode == "round_robin":
            return order[: self.batch]
        chosen = [a for a in order if a["skip"] >= self.max_skip][: self.batch]
        rest = [a for a in order if a not in chosen]
        need = self.batch - len(chosen)
        if not rest or need <= 0:
            return chosen
        resident = self.policy.resident_mask()
        union = np.zeros_like(resident)
        for a in chosen:
            union |= self._mask(a)
        cand = np.stack([self._mask(a) for a in rest])
        if self.search == "exhaustive" and math.comb(len(rest), need) <= self.max_combos:
            self.exhaustive_decisions += 1
            idx = np.array(list(itertools.combinations(range(len(rest)), need)))
            groups = np.bitwise_or.reduce(cand[idx], axis=1) | union
            best = idx[int(np.argmin(misses(groups, resident)))]
            return chosen + [rest[i] for i in best]
        while rest and len(chosen) < self.batch:
            i = int(np.argmin(misses(cand | union, resident)))
            union |= cand[i]
            chosen.append(rest.pop(i))
            cand = np.delete(cand, i, axis=0)
        return chosen

    def steps(self, requests, config, start_step=0):
        queue, active = list(requests), []
        self.gaps, self.batch_sizes, self.decisions, self.exhaustive_decisions = [], [], 0, 0
        step_id, now, seq = start_step, 0, 0
        held, held_left = [], 0
        while queue or active:
            started = []
            while len(active) < self.pool and queue:
                r = queue.pop(0)
                active.append({"req": r, "t": 0, "last": now - 1, "skip": 0, "seq": seq})  # seq: index in requests
                started.append(r)
                seq += 1
            alive = {id(a) for a in active}
            if held_left <= 0 or any(id(a) not in alive for a in held):
                held, held_left = self._choose(active), self.hold
            chosen = held
            held_left -= 1
            ids = {id(a) for a in chosen}
            rows = [a for a in active if id(a) in ids]  # entry order: admission order
            step = Step(step_id, tuple(StepRow(a["req"].request_id, a["t"], a["seq"]) for a in rows))
            finished = tuple(a["req"] for a in rows if a["t"] + 1 == _limit(a["req"], config))
            yield ScheduledStep(step, tuple(started), finished)
            self.batch_sizes.append(len(rows))
            for a in active:
                if id(a) in ids:
                    if a["t"] > 0:
                        self.gaps.append(now - a["last"])
                    a["t"], a["last"], a["skip"] = a["t"] + 1, now, 0
                else:
                    a["skip"] += 1
            done = {r.request_id for r in finished}
            active = [a for a in active if a["req"].request_id not in done]
            step_id += 1
            now += 1

    def summary(self):
        n = len(self.batch_sizes)
        return {
            "steps": n,
            "mean_batch": sum(self.batch_sizes) / n if n else 0.0,
            "token_gap_mean": sum(self.gaps) / len(self.gaps) if self.gaps else 0.0,
            "token_gap_p99": _pct(self.gaps, 0.99),
            "token_gap_max": float(max(self.gaps, default=0)),
            "decisions": self.decisions,
            "exhaustive_decisions": self.exhaustive_decisions,
        }


class AdmissionScheduler:
    """``arrivals[i]``: arrival step of the i-th request (default: all at 0). Only arrived
    requests wait; with nothing running and nothing arrived, time skips to the next arrival.
    ``window`` counts the oldest arrived waiting requests; ``None`` with the oracle means all."""

    def __init__(self, masks, policy, *, batch, mode, window=None, horizon=None, arrivals=None):
        if mode not in ("fifo", "oracle"):
            raise ValueError(mode)
        if mode == "oracle" and not horizon:
            raise ValueError("oracle needs a horizon")
        self.masks, self.policy = masks, policy
        self.batch, self.mode, self.window, self.horizon = batch, mode, window, horizon
        self.arrivals = arrivals
        self.waits, self.batch_sizes, self.displaced, self.waiting_steps = [], [], 0, 0

    def _future(self, request_id, t):
        m = self.masks.get(request_id)
        return np.bitwise_or.reduce(m[t : t + self.horizon], axis=0)

    def steps(self, requests, config, start_step=0):
        arrivals = list(self.arrivals) if self.arrivals is not None else [0.0] * len(requests)
        if len(arrivals) < len(requests):
            raise ValueError("fewer arrivals than requests")
        index = {r.request_id: i for i, r in enumerate(requests)}
        pending = sorted(range(len(requests)), key=lambda i: (arrivals[i], i))
        rank = {requests[i].request_id: n for n, i in enumerate(pending)}  # FIFO position
        queue, active, cursor = [], [], 0
        self.overtaken = []
        self.waits, self.batch_sizes, self.displaced, self.waiting_steps = [], [], 0, 0
        step_id, clock = start_step, 0.0
        while cursor < len(pending) or queue or active:
            if not active and not queue and arrivals[pending[cursor]] > clock:
                clock = arrivals[pending[cursor]]  # idle until the next arrival
            while cursor < len(pending) and arrivals[pending[cursor]] <= clock:
                queue.append(requests[pending[cursor]])
                cursor += 1
            started = []
            if len(active) < self.batch and queue:
                if self.mode == "oracle":
                    covered = self.policy.resident_mask().copy()
                    for a in active:
                        covered |= self._future(a["req"].request_id, a["t"])
                while len(active) < self.batch and queue:
                    if self.mode == "fifo":
                        i = 0
                    else:
                        window = queue if self.window is None else queue[: self.window]
                        cand = np.stack([self._future(r.request_id, 0) for r in window])
                        i = int(np.argmin(misses(cand, covered)))
                        covered |= cand[i]
                    self.displaced += i > 0
                    r = queue.pop(i)
                    active.append({"req": r, "t": 0})
                    started.append(r)
                    self.waits.append(clock - arrivals[index[r.request_id]])
                    # Admitted later than its FIFO position by this many admissions.
                    self.overtaken.append(len(self.waits) - 1 - rank[r.request_id])
            self.waiting_steps += bool(queue)
            step = Step(step_id, tuple(StepRow(a["req"].request_id, a["t"], index[a["req"].request_id]) for a in active))
            finished = tuple(a["req"] for a in active if a["t"] + 1 == _limit(a["req"], config))
            yield ScheduledStep(step, tuple(started), finished)
            self.batch_sizes.append(len(active))
            done = {r.request_id for r in finished}
            active = [{**a, "t": a["t"] + 1} for a in active if a["req"].request_id not in done]
            step_id += 1
            clock += 1

    def summary(self):
        n = len(self.batch_sizes)
        return {
            "steps": n,
            "mean_batch": sum(self.batch_sizes) / n if n else 0.0,
            "admission_wait_mean": sum(self.waits) / len(self.waits) if self.waits else 0.0,
            "admission_wait_p95": _pct(self.waits, 0.95),
            "admission_wait_max": float(max(self.waits, default=0)),
            "admitted_out_of_order": self.displaced,
            "steps_with_waiting": self.waiting_steps / n if n else 0.0,
            "overtaken_max": float(max(getattr(self, "overtaken", []), default=0)),
            # Every running request decodes every step.
            "token_gap_mean": 1.0 if n else 0.0,
            "token_gap_p99": 1.0 if n else 0.0,
            "token_gap_max": 1.0 if n else 0.0,
        }
