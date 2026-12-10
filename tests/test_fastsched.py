import json
import unittest
from pathlib import Path

import numpy as np

from eab.arrivals import bursts, poisson
from eab.fastsched import run_admission

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset/router_results_sample100/benchmark.json"
RESULTS = ROOT / "results/admission-open-sample100.json"


def sample_routes(seed):
    from expertcache.contracts import SchedulerConfig
    from expertcache.data import Dataset
    from expertcache.scheduler import select_requests

    ds = Dataset(str(DATASET))
    reqs = select_requests(ds, SchedulerConfig(order="shuffled", seed=seed))
    return np.stack([np.asarray(ds.arrays[r.request_id])[:, list(ds.spec.valid_layers), :] for r in reqs])


@unittest.skipUnless(DATASET.exists() and RESULTS.exists(), "sample100 or ECB open results missing")
class MatchesECB(unittest.TestCase):
    def test_reproduces_ecb_admission_open(self):
        """Same page-ins as the ECB runs in results/admission-open-sample100.json (seed 0)."""
        rows = {(r["k"], r["arrival"], r["batch"], r["variant"]): r
                for r in json.loads(RESULTS.read_text())["rows"]}
        routes = sample_routes(0)
        n = routes.shape[0]
        for (k, arr, batch, variant) in [(64, "poisson", 16, "fifo"), (26, "bursts4", 16, "oracle-w16"),
                                         (128, "poisson", 8, "oracle-w8")]:
            rate = 16 / 512
            arrivals = poisson(n, rate, seed=0) if arr == "poisson" else bursts(n, rate, 4, seed=0)
            window = None if variant == "fifo" else int(variant.split("-w")[1])
            r = run_admission(routes, arrivals, batch=batch, k=k, mode="fifo" if variant == "fifo" else "oracle",
                              window=window, horizon=128)
            ecb = rows[(k, arr, batch, variant)]
            self.assertAlmostEqual(r["page_ins_per_token"], ecb["page_ins_per_token"], places=9,
                                   msg=(k, arr, batch, variant))
            self.assertAlmostEqual(r["steps_with_waiting"], ecb["schedule"]["steps_with_waiting"], places=9)


if __name__ == "__main__":
    unittest.main()
