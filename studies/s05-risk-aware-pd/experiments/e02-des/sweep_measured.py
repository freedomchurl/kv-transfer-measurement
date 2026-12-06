"""e02 v4: replay the measured same-host transfer-time residuals (e09) in the simulator.

Residual of a transfer = duration / (median duration alone x time-averaged overlap), from the per-transfer logs of
e09 (7B and 14B, cells with 2+ clients), rescaled to mean 1. It is the part of the spread that overlap does not explain.
Regimes: N0 (both links stable, control), M1 (remote link has the measured residuals, local stable, same mean),
M0 (both links have the measured residuals).
Calibration and link speed as in sweep_links.py at 0.4 GB/s (the measured same-host path) and 1.25 GB/s.
Run from the repo root:  uv run python studies/s05-risk-aware-pd/experiments/e02-des/sweep_measured.py
Development DES: not paper numbers until rerun on a clean tree and described in the paper as simulation.
"""
from __future__ import annotations

import json
import statistics as st
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import des  # noqa: E402
import sweep_links  # noqa: E402

D = Path("results/s05-risk-aware-pd/e09-model-size/raw/e09")


def residuals():
    out = []
    for tag in ("Qwen2.5-7B-Instruct", "Qwen2.5-14B-Instruct"):
        X = [json.loads(l) for l in (D / f"{tag}_xfer.jsonl").read_text().splitlines()]
        i = next(j for j, x in enumerate(X) if x.get("marker") == "load") + 1
        seg = [x for x in X[i:] if "dur_s" in x][1:]
        ev = [(x["t"] - x["dur_s"], x["t"], x["dur_s"]) for x in seg]
        ov = [sum(max(0.0, min(e, e2) - max(s, s2)) for s2, e2, _ in ev) / d for s, e, d in ev]
        alone = st.median(d for _, _, d in ev[:24])
        out += [d / (alone * o) for (_, _, d), o in zip(ev[24:], ov[24:])]
    a = np.sort(np.array(out)); return a / a.mean()


EPS = residuals()
SPEEDS = (0.4, 1.25)
REGS = ("N0", "M1", "M0")
LOADS = (0.6, 0.9)
POLS = ("B3", "B4", "RAPD")
SEEDS = range(1, 11)
N = 3000


def one(job):
    speed, regime, load, policy, seed = job
    sweep_links.calibrate(speed, 1.0)
    des.EPS = EPS
    w = des.make_workload(seed, N, load, regime)
    r = des.simulate(w, policy, "T1", mc_seed=1000 + seed)
    return dict(speed=speed, regime=regime, load=load, policy=policy, seed=seed, attainment=r["attainment"],
                remote=r["share"]["remote"], colocated=r["share"]["colocated"])


def main():
    print(f"residuals: n={len(EPS)} CV={EPS.std():.2f} p10={np.quantile(EPS,.1):.2f} p50={np.quantile(EPS,.5):.2f} p90={np.quantile(EPS,.9):.2f} max={EPS.max():.2f}")
    jobs = [(sp, rg, ld, p, s) for sp in SPEEDS for rg in REGS for ld in LOADS for p in POLS for s in SEEDS]
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(one, jobs, chunksize=8))
    cell = {}
    for r in rows:
        cell.setdefault((r["speed"], r["regime"], r["load"]), {}).setdefault(r["policy"], {})[r["seed"]] = r
    rng = np.random.default_rng(0)
    summary = []
    print("speed regime load |    B3    B4  RAPD | RAPD-B3 [95% CI] | RAPD-B4 | colocated share B3/RAPD")
    for key, pol in sorted(cell.items()):
        seeds = sorted(pol["RAPD"])
        mean = {p: float(np.mean([pol[p][s]["attainment"] for s in seeds])) for p in pol}
        row = dict(speed=key[0], regime=key[1], load=key[2], mean=mean)
        for b in ("B3", "B4"):
            d = np.array([pol["RAPD"][s]["attainment"] - pol[b][s]["attainment"] for s in seeds])
            bm = rng.choice(d, (2000, len(d))).mean(1)
            row[f"rapd_minus_{b}"] = dict(mean=float(d.mean()), lo=float(np.quantile(bm, .025)), hi=float(np.quantile(bm, .975)))
        row["colocated_share"] = {p: float(np.mean([pol[p][s]["colocated"] for s in seeds])) for p in pol}
        summary.append(row)
        a = row["rapd_minus_B3"]
        print(f"{key[0]:5.2f} {key[1]:>4} {key[2]:4} | {mean['B3']:.3f} {mean['B4']:.3f} {mean['RAPD']:.3f} | {100*a['mean']:+5.1f} [{100*a['lo']:+.1f},{100*a['hi']:+.1f}] | {100*row['rapd_minus_B4']['mean']:+5.1f} | {row['colocated_share']['B3']:.2f}/{row['colocated_share']['RAPD']:.2f}")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip())
    Path("results/s05-risk-aware-pd/e02-des/measured-v4.json").write_text(json.dumps(dict(
        purpose="development DES with measured same-host residuals (e09); not paper numbers", commit=commit, dirty=dirty,
        residuals=dict(n=int(len(EPS)), cv=float(EPS.std()), p10=float(np.quantile(EPS, .1)), p50=float(np.quantile(EPS, .5)),
                       p90=float(np.quantile(EPS, .9)), max=float(EPS.max())),
        summary=summary, rows=rows), indent=1))


if __name__ == "__main__":
    main()
