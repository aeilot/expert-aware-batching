import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from expertcache.contracts import SchedulerConfig

from eab.arrivals import ArrivalFIFOScheduler, all_at_once
from eab.oracle import AdmissionScheduler, RouteMasks, SubBatchScheduler, misses

DATASET = Path(__file__).resolve().parents[1] / "dataset/router_results_sample100/benchmark.json"


class FakeMasks:
    """request -> [token, layer=1, word=1] masks built from explicit expert sets."""

    def __init__(self, routes):
        self.m = {}
        for rid, tokens in routes.items():
            a = np.zeros((len(tokens), 1, 1), dtype=np.uint64)
            for t, experts in enumerate(tokens):
                for e in experts:
                    a[t, 0, 0] |= np.uint64(1) << np.uint64(e)
            self.m[rid] = a

    def get(self, rid):
        return self.m[rid]


def fake_policy(resident=()):
    mask = np.zeros((1, 1), dtype=np.uint64)
    for e in resident:
        mask[0, 0] |= np.uint64(1) << np.uint64(e)
    return SimpleNamespace(resident_mask=lambda: mask)


def reqs(ids, tokens):
    return [SimpleNamespace(request_id=i, token_count=tokens) for i in ids]


def schedule(sched, requests, config):
    return [[(r.request_id, r.token_index) for r in s.step.rows] for s in sched.steps(requests, config)]


def check_progress(test, steps, requests, config):
    """Every request decodes each of its tokens exactly once, in order."""
    seen = defaultdict(list)
    for rows in steps:
        for rid, t in rows:
            seen[rid].append(t)
    for r in requests:
        test.assertEqual(seen[r.request_id], list(range(min(r.token_count, config.max_tokens or r.token_count))))


class SubBatch(unittest.TestCase):
    def test_round_robin_alternates(self):
        requests, config = reqs("abcd", 4), SchedulerConfig(batch_size=1)
        masks = FakeMasks({r: [[0]] * 4 for r in "abcd"})
        s = SubBatchScheduler(masks, fake_policy(), pool=4, batch=2, mode="round_robin")
        steps = schedule(s, requests, config)
        check_progress(self, steps, requests, config)
        self.assertEqual(steps[:2], [[("a", 0), ("b", 0)], [("c", 0), ("d", 0)]])
        self.assertEqual(set(s.gaps), {2})

    def test_oracle_groups_requests_with_shared_experts(self):
        # a and c use experts {1, 2}; b and d use {5, 6}; 1 and 2 are resident.
        routes = {"a": [[1, 2]] * 3, "b": [[5, 6]] * 3, "c": [[1, 2]] * 3, "d": [[5, 6]] * 3}
        requests, config = reqs("abcd", 3), SchedulerConfig(batch_size=1)
        s = SubBatchScheduler(FakeMasks(routes), fake_policy([1, 2]), pool=4, batch=2, mode="oracle", max_skip=3)
        steps = schedule(s, requests, config)
        self.assertEqual(steps[0], [("a", 0), ("c", 0)])
        check_progress(self, steps, requests, config)

    def test_oracle_respects_max_skip(self):
        # b would never be picked on cost alone (it always needs non-resident experts).
        routes = {"a": [[1]] * 8, "b": [[9]] * 8, "c": [[1]] * 8}
        requests, config = reqs("abc", 8), SchedulerConfig(batch_size=1)
        s = SubBatchScheduler(FakeMasks(routes), fake_policy([1]), pool=3, batch=2, mode="oracle", max_skip=2)
        steps = schedule(s, requests, config)
        check_progress(self, steps, requests, config)
        self.assertLessEqual(max(s.gaps), 3)


class StrongerOracles(unittest.TestCase):
    def test_exhaustive_beats_greedy(self):
        # Greedy takes a (1 miss alone), then any partner makes 3; {b, c} needs only 2.
        routes = {"a": [[1]], "b": [[2, 3]], "c": [[2, 3]]}
        requests, config = reqs("abc", 1), SchedulerConfig(batch_size=1)
        for search, first in (("greedy", {"a"}), ("exhaustive", {"b", "c"})):
            s = SubBatchScheduler(FakeMasks(routes), fake_policy(), pool=3, batch=2, mode="oracle",
                                  max_skip=5, search=search)
            steps = schedule(s, requests, config)
            self.assertTrue(first <= {rid for rid, _ in steps[0]}, search)
            check_progress(self, steps, requests, config)

    def test_horizon_prefers_lasting_overlap(self):
        # Now, b shares a's expert 1; over the next 4 tokens, c shares a's experts more.
        routes = {"a": [[1], [2], [2], [2]], "b": [[1], [7], [8], [9]], "c": [[3], [2], [2], [2]]}
        requests, config = reqs("abc", 4), SchedulerConfig(batch_size=1)
        pick = {}
        for h in (1, 4):
            s = SubBatchScheduler(FakeMasks(routes), fake_policy([1]), pool=3, batch=2, mode="oracle",
                                  max_skip=5, horizon=h)
            steps = schedule(s, requests, config)
            pick[h] = {rid for rid, _ in steps[0]}
            check_progress(self, steps, requests, config)
        self.assertEqual(pick[1], {"a", "b"})
        self.assertEqual(pick[4], {"a", "c"})

    def test_hold_keeps_the_group(self):
        requests, config = reqs("abcd", 6), SchedulerConfig(batch_size=1)
        masks = FakeMasks({r: [[0]] * 6 for r in "abcd"})
        s = SubBatchScheduler(masks, fake_policy(), pool=4, batch=2, mode="round_robin", hold=3)
        steps = schedule(s, requests, config)
        self.assertEqual([{rid for rid, _ in st} for st in steps[:6]],
                         [{"a", "b"}] * 3 + [{"c", "d"}] * 3)
        check_progress(self, steps, requests, config)
        self.assertEqual(max(s.gaps), 4)


class Admission(unittest.TestCase):
    def test_fifo_is_ecb_fifo(self):
        requests, config = reqs([f"r{i}" for i in range(7)], 5), SchedulerConfig(batch_size=3)
        masks = FakeMasks({r.request_id: [[0]] * 5 for r in requests})
        ours = schedule(AdmissionScheduler(masks, fake_policy(), batch=3, mode="fifo"), requests, config)
        ref = schedule(ArrivalFIFOScheduler(all_at_once(7)), requests, config)
        self.assertEqual(ours, ref)

    def test_fifo_with_arrivals_is_arrival_fifo(self):
        requests, config = reqs([f"r{i}" for i in range(6)], 3), SchedulerConfig(batch_size=2)
        masks = FakeMasks({r.request_id: [[0]] * 3 for r in requests})
        arrivals = [0, 0.5, 1, 9, 9, 20]
        s = AdmissionScheduler(masks, fake_policy(), batch=2, mode="fifo", arrivals=arrivals)
        ours = schedule(s, requests, config)
        ref_s = ArrivalFIFOScheduler(arrivals)
        self.assertEqual(ours, schedule(ref_s, requests, config))
        ref = ref_s.stats
        self.assertEqual(sorted(s.waits), sorted(ref.admitted[r] - ref.arrival[r] for r in ref.admitted))

    def test_oracle_window_none_considers_every_arrived_request(self):
        # d (last in line) matches the running request; only an unbounded window reaches it.
        routes = {"a": [[1]] * 4, "b": [[7]] * 4, "c": [[8]] * 4, "d": [[1]] * 4}
        requests, config = reqs("abcd", 4), SchedulerConfig(batch_size=2)
        picks = {}
        for window in (2, None):
            s = AdmissionScheduler(FakeMasks(routes), fake_policy(), batch=2, mode="oracle",
                                   window=window, horizon=2)
            steps = schedule(s, requests, config)
            picks[window] = {rid for rid, _ in steps[0]}
            check_progress(self, steps, requests, config)
        self.assertEqual(picks[None], {"a", "d"})
        self.assertNotIn("d", picks[2])

    def test_oracle_admits_the_most_similar_request(self):
        routes = {"a": [[1]] * 4, "b": [[7]] * 4, "c": [[1]] * 4, "d": [[7]] * 4}
        requests, config = reqs("abcd", 4), SchedulerConfig(batch_size=2)
        s = AdmissionScheduler(FakeMasks(routes), fake_policy(), batch=2, mode="oracle", window=3, horizon=2)
        steps = schedule(s, requests, config)
        self.assertEqual(steps[0], [("a", 0), ("c", 0)])  # c over b: it shares a's expert
        check_progress(self, steps, requests, config)
        self.assertEqual(s.displaced, 1)


@unittest.skipUnless(DATASET.exists(), "sample100 dataset not downloaded")
class WithDataset(unittest.TestCase):
    def test_route_masks_match_routes(self):
        from expertcache.data import Dataset

        ds = Dataset(str(DATASET))
        masks = RouteMasks(ds)
        rid = ds.spec.requests[3].request_id
        m = masks.get(rid)
        for t in (0, 100, 511):
            for i, l in enumerate(ds.spec.valid_layers):
                bits = {w * 64 + b for w in range(m.shape[-1]) for b in range(64) if int(m[t, i, w]) >> b & 1}
                self.assertEqual(bits, set(ds.routes(rid, t, l)))
        self.assertEqual(int(misses(m[0], np.zeros_like(m[0]))), 6 * len(ds.spec.valid_layers))

    def test_runs_in_ecb_and_beats_round_robin_on_misses(self):
        from expertcache.data import Dataset
        from expertcache.runner import Benchmark

        from eab.config import paged_config
        from eab.policies import PagedLRU

        results = {}
        for mode in ("round_robin", "oracle"):
            config = paged_config(str(DATASET), 26, batch_size=1, max_requests=8, max_tokens=64, seed=0)
            policy = PagedLRU(26)
            masks = RouteMasks(Dataset(config.dataset))
            sched = SubBatchScheduler(masks, policy, pool=8, batch=4, mode=mode,
                                      max_skip=4 if mode == "oracle" else None)
            with tempfile.TemporaryDirectory() as tmp:
                Benchmark(config, policy=policy, scheduler=sched).run(Path(tmp) / "run")
                summary = json.loads((Path(tmp) / "run/summary.json").read_text())
            self.assertEqual(summary["hit_rate"]["count"], 8 * 64 * 40)
            results[mode] = summary["transfer"]["phases"]["evaluation"]["load_count"]
        self.assertLess(results["oracle"], results["round_robin"])


if __name__ == "__main__":
    unittest.main()
