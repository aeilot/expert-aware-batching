"""Request arrivals and a FIFO continuous-batching scheduler that honours them.

Time is counted in decode steps: there is no timing model, so a step is one token for every
active request, and an idle gap (nothing active, nothing arrived) is skipped. A request
alone needs as many steps as it has tokens (512 in the ECB traces), so an arrival rate of
``r`` requests per step offers a load of ``r * tokens`` concurrently active requests.
"""

import bisect
import random
from dataclasses import dataclass, field

from expertcache.api import Step, StepRow


def all_at_once(n: int) -> list[float]:
    return [0.0] * n


def poisson(n: int, rate: float, seed: int = 0) -> list[float]:
    """Independent arrivals, ``rate`` requests per step on average."""
    rng, t, out = random.Random(seed), 0.0, []
    for _ in range(n):
        t += rng.expovariate(rate)
        out.append(t)
    return out


def bursts(n: int, rate: float, burst_size: int, seed: int = 0) -> list[float]:
    """Groups of ``burst_size`` requests arriving together (e.g. subagent fan-out); groups
    arrive as a Poisson process, so the request rate is still ``rate`` on average."""
    rng, t, out = random.Random(seed), 0.0, []
    while len(out) < n:
        t += rng.expovariate(rate / burst_size)
        out.extend([t] * min(burst_size, n - len(out)))
    return out


@dataclass
class ScheduleStats:
    """Filled while the schedule is consumed; read it after the run."""

    arrival: dict = field(default_factory=dict)
    admitted: dict = field(default_factory=dict)
    finished: dict = field(default_factory=dict)
    batch_sizes: list = field(default_factory=list)
    ready_counts: list = field(default_factory=list)

    def summary(self) -> dict:
        waits = sorted(self.admitted[r] - self.arrival[r] for r in self.admitted)
        n = len(self.batch_sizes)
        pct = lambda q: waits[min(len(waits) - 1, int(q * len(waits)))] if waits else 0.0
        return {
            "steps": n,
            "mean_batch": sum(self.batch_sizes) / n if n else 0.0,
            "mean_ready": sum(self.ready_counts) / n if n else 0.0,
            "steps_with_waiting": sum(r > b for r, b in zip(self.ready_counts, self.batch_sizes)) / n if n else 0.0,
            "queue_wait_mean": sum(waits) / len(waits) if waits else 0.0,
            "queue_wait_p50": pct(0.50),
            "queue_wait_p95": pct(0.95),
        }


class ArrivalFIFOScheduler:
    """FIFO continuous batching over arrivals: up to ``config.batch_size`` active requests;
    a freed slot goes to the earliest arrived waiting request at the next step.

    ``arrivals[i]`` is the arrival step of the i-th request in ECB's selected order. With
    every arrival at 0 this is ECB's ``DecodeScheduler``.
    """

    def __init__(self, arrivals):
        self.arrivals = list(arrivals)
        self.stats = ScheduleStats()

    def steps(self, requests, config, start_step=0):
        from expertcache.scheduler import ScheduledStep

        if len(self.arrivals) < len(requests):
            raise ValueError("fewer arrivals than requests")
        order = sorted(range(len(requests)), key=lambda i: (self.arrivals[i], i))
        arrived = [self.arrivals[i] for i in order]
        stats = self.stats = ScheduleStats()
        active, cursor, clock, step_id = [], 0, 0.0, start_step
        while cursor < len(order) or active:
            if not active and self.arrivals[order[cursor]] > clock:
                clock = self.arrivals[order[cursor]]  # idle until the next arrival
            started = []
            while len(active) < config.batch_size and cursor < len(order) and self.arrivals[order[cursor]] <= clock:
                i = order[cursor]
                r = requests[i]
                active.append([i, r, 0])
                started.append(r)
                stats.arrival[r.request_id] = self.arrivals[i]
                stats.admitted[r.request_id] = clock
                cursor += 1
            waiting = bisect.bisect_right(arrived, clock) - cursor
            stats.batch_sizes.append(len(active))
            stats.ready_counts.append(len(active) + waiting)
            step = Step(step_id, tuple(StepRow(r.request_id, t, i) for i, r, t in active))
            limit = lambda r: min(r.token_count, config.max_tokens or r.token_count)
            finished = tuple(r for _, r, t in active if t + 1 == limit(r))
            yield ScheduledStep(step, tuple(started), finished)
            for r in finished:
                stats.finished[r.request_id] = clock + 1
            done = {r.request_id for r in finished}
            active = [[i, r, t + 1] for i, r, t in active if r.request_id not in done]
            step_id += 1
            clock += 1
