"""e02 v6: the full policy ladder on the calibrated configuration of sweep_links.py.

v6 (2026-12-02) adds capacity controls: B0 colocated on worker C only; B0pool every GPU of the pool (4) as a
colocated worker, earliest first token; B1b always split over the better link (nominal estimate).
v5 (baselines-v6.json, commit 49cc79b) is reproduced exactly by this code for its policies.

Policies: B1 always split over the first link; B2 queue-aware with the nominal link time; B3 recent mean;
B4 0.95 quantile; RAPD violation probability with fallback; oracle (diagnostic: sees its own transfer draw).
All use the same objective (SLO-normalized outcome) and the same pool.
Run from the repo root:  uv run python studies/s05-risk-aware-pd/experiments/e02-des/sweep_baselines.py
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

SPEEDS = (0.4, 1.25, 12.5)
CASES = (("N0", 1.0), ("N2", 1.0), ("N5", 4.0))
LOADS = (0.6, 0.9)
POLS = ("B0", "B0pool", "B1", "B1b", "B2", "B3", "B4", "RAPD", "oracle")
SEEDS = range(1, 11)


def one(job):
    speed, regime, bg, load, policy, seed = job
    sl.calibrate(speed, bg)
    w = des.make_workload(seed, sl.N, load, regime)
    r = des.simulate(w, policy, "T1", mc_seed=1000 + seed)
    return dict(speed=speed, regime=regime, bg=bg, load=load, policy=policy, seed=seed, attainment=r["attainment"],
                ttft_p50_ms=r["ttft_p50_ms"], ttft_p99_ms=r["ttft_p99_ms"], colocated=r["share"]["colocated"], remote=r["share"]["remote"])


def main():
    jobs = [(sp, rg, bg, ld, p, s) for sp in SPEEDS for rg, bg in CASES for ld in LOADS for p in POLS for s in SEEDS]
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(one, jobs, chunksize=8))
    cell = {}
    for r in rows:
        cell.setdefault((r["speed"], r["regime"], r["bg"], r["load"]), {}).setdefault(r["policy"], []).append(r)
    summary = [dict(speed=k[0], regime=k[1], bg=k[2], load=k[3],
                    attainment={p: float(np.mean([x["attainment"] for x in v])) for p, v in pol.items()},
                    colocated_share={p: float(np.mean([x["colocated"] for x in v])) for p, v in pol.items()},
                    ttft_p99_ms={p: float(np.mean([x["ttft_p99_ms"] for x in v])) for p, v in pol.items()})
               for k, pol in sorted(cell.items())]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip())
    Path("results/s05-risk-aware-pd/e02-des/baselines-v6.json").write_text(json.dumps(dict(
        purpose="calibrated DES, full policy ladder with capacity controls (simulation)", commit=commit, dirty=dirty, n=sl.N, seeds=len(SEEDS),
        policies=POLS, summary=summary, rows=rows), indent=1))
    for s in summary:
        print(s["speed"], s["regime"], s["bg"], s["load"], {p: round(100 * v, 1) for p, v in s["attainment"].items()})


if __name__ == "__main__":
    main()
