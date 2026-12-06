"""e02 colocated-model sensitivity (2026-12-02).

The colocated worker's decode slowdown, TD * (1 + C_BASE + C_SLOPE * min(active, C_CAP) / C_CAP), is a modelling
assumption, not calibrated on a measurement. This sweep varies C_SLOPE (default 0.6) and reports, for each value,
the equal-GPU colocated pool (B0pool), split over the better link (B1b), the mean policy (B3) and the
distribution-aware policy (RAPD), on the calibrated configuration of sweep_links.py.
Question: does the comparison between estimates (B3 vs RAPD) depend on this assumption, and how large is the
gain of path choice over an equal-GPU colocated pool under each value?
Run from the repo root:  uv run python studies/s05-risk-aware-pd/experiments/e02-des/sweep_colo_sensitivity.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import des  # noqa: E402
import sweep_links as sl  # noqa: E402

SLOPES = (0.0, 0.3, 0.6, 1.2)
SPEEDS = (0.4, 1.25, 12.5)
CASES = (("N0", 1.0), ("N2", 1.0), ("N5", 4.0))
LOADS = (0.6, 0.9)
POLS = ("B0pool", "B1b", "B3", "RAPD")
SEEDS = range(1, 11)


def one(job):
    slope, speed, regime, bg, load, policy, seed = job
    sl.calibrate(speed, bg)
    des.C_SLOPE = slope
    w = des.make_workload(seed, sl.N, load, regime)
    r = des.simulate(w, policy, "T1", mc_seed=1000 + seed)
    return dict(c_slope=slope, speed=speed, regime=regime, bg=bg, load=load, policy=policy, seed=seed,
                attainment=r["attainment"], colocated=r["share"]["colocated"])


def main():
    jobs = [(c, sp, rg, bg, ld, p, s) for c in SLOPES for sp in SPEEDS for rg, bg in CASES for ld in LOADS
            for p in POLS for s in SEEDS]
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(one, jobs, chunksize=8))
    cell = {}
    for r in rows:
        cell.setdefault((r["c_slope"], r["speed"], r["regime"], r["bg"], r["load"]), {}).setdefault(r["policy"], []).append(r)
    summary = []
    for k, pol in sorted(cell.items()):
        b3 = np.array([x["attainment"] for x in sorted(pol["B3"], key=lambda x: x["seed"])])
        rp = np.array([x["attainment"] for x in sorted(pol["RAPD"], key=lambda x: x["seed"])])
        summary.append(dict(c_slope=k[0], speed=k[1], regime=k[2], bg=k[3], load=k[4],
                            attainment={p: float(np.mean([x["attainment"] for x in v])) for p, v in pol.items()},
                            colocated_share={p: float(np.mean([x["colocated"] for x in v])) for p, v in pol.items()},
                            rapd_minus_b3=float(np.mean(rp - b3))))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip())
    Path("results/s05-risk-aware-pd/e02-des/colo-sensitivity-v1.json").write_text(json.dumps(dict(
        purpose="calibrated DES, sensitivity to the colocated decode-slowdown slope (simulation)", commit=commit,
        dirty=dirty, n=sl.N, seeds=len(SEEDS), slopes=SLOPES, policies=POLS, default_slope=0.6,
        summary=summary, rows=rows), indent=1))
    for s in summary:
        print(s["c_slope"], s["speed"], s["regime"], s["load"], {p: round(100 * v, 1) for p, v in s["attainment"].items()},
              "RAPD-B3 %+.1f" % (100 * s["rapd_minus_b3"]))


if __name__ == "__main__":
    main()
