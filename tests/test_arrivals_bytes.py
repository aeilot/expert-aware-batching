import unittest
from types import SimpleNamespace

from expertcache.contracts import SchedulerConfig
from expertcache.scheduler import DecodeScheduler

from eab.arrivals import ArrivalFIFOScheduler, all_at_once, bursts, poisson
from eab.expert_bytes import DEEPSEEK_V4_FLASH, expert_bytes


def reqs(n, tokens):
    return [SimpleNamespace(request_id=f"r{i}", token_count=tokens) for i in range(n)]


def rows(scheduled):
    return [[(r.request_id, r.token_index) for r in s.step.rows] for s in scheduled]


class Arrivals(unittest.TestCase):
    def test_all_at_once_is_ecb_fifo(self):
        requests, config = reqs(7, 5), SchedulerConfig(batch_size=3)
        ours = list(ArrivalFIFOScheduler(all_at_once(7)).steps(requests, config))
        ecb = list(DecodeScheduler().steps(requests, config))
        self.assertEqual(rows(ours), rows(ecb))

    def test_waits_for_arrivals_and_skips_idle_time(self):
        requests, config = reqs(3, 2), SchedulerConfig(batch_size=2)
        s = ArrivalFIFOScheduler([0, 0.5, 10])
        out = rows(s.steps(requests, config))
        # r1 arrives mid-step and joins at the next step; r2 arrives after an idle gap.
        self.assertEqual(out, [[("r0", 0)], [("r0", 1), ("r1", 0)], [("r1", 1)], [("r2", 0)], [("r2", 1)]])
        self.assertEqual(s.stats.admitted, {"r0": 0, "r1": 1, "r2": 10})
        self.assertAlmostEqual(s.stats.summary()["queue_wait_mean"], 0.5 / 3)

    def test_batch_limit_queues_ready_requests(self):
        requests, config = reqs(4, 3), SchedulerConfig(batch_size=2)
        s = ArrivalFIFOScheduler(all_at_once(4))
        list(s.steps(requests, config))
        self.assertEqual(s.stats.ready_counts, [4, 4, 4, 2, 2, 2])
        self.assertEqual(s.stats.summary()["steps_with_waiting"], 0.5)

    def test_generators(self):
        p = poisson(2000, 0.25, seed=3)
        self.assertEqual(p, sorted(p))
        self.assertAlmostEqual(len(p) / p[-1], 0.25, delta=0.03)
        b = bursts(10, 0.5, 4, seed=3)
        self.assertEqual(len(b), 10)
        self.assertEqual(len(set(b[:4])), 1)
        self.assertEqual(len(set(b)), 3)


class ExpertBytes(unittest.TestCase):
    def test_deepseek_v4_flash_matches_sglang_docs(self):
        # SGLang's Paged Experts docs: DeepSeek-V4-Flash has 137 GiB of experts (MXFP4).
        total = 43 * 256 * expert_bytes(DEEPSEEK_V4_FLASH, "mxfp4")
        self.assertAlmostEqual(total / 2**30, 137, delta=0.5)

    def test_formats(self):
        p = DEEPSEEK_V4_FLASH.params
        self.assertEqual(p, 25_165_824)
        self.assertEqual(expert_bytes(DEEPSEEK_V4_FLASH, "bf16"), 2 * p)
        self.assertEqual(expert_bytes(DEEPSEEK_V4_FLASH, "mxfp4"), 13_369_344)
        self.assertEqual(expert_bytes(DEEPSEEK_V4_FLASH, "int8_per_channel"), p + 8 * 8192)


if __name__ == "__main__":
    unittest.main()
