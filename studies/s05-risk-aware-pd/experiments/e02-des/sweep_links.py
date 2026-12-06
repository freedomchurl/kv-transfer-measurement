"""e02 v3: link-speed sweep with parameters calibrated on e04/e05 (Qwen2.5-7B on A40).

Calibration: prefill = 30 + 0.150 ms/token (120/370/1,092 ms at 598/2,353/7,081 tokens), other P/D overhead 125 ms,
decode step 28 ms, KV 58 KB/token, sharing exponent 0.6 (transfer avg x3.4 at 8 concurrent clients; an
approximation, since the true overlap count was not observed).
Link speed sets the nominal transfer time: T_NOM = 1024 tokens x 58 KB / speed.
Regimes: N0 identical links; N2 same mean, long tail; N3 good/bad; N5 remote link shared with background flows
(mean 1, 4 or 16 concurrent flows, lifetime 2 s), normalized to the same mean transfer time as the local link:
the contention-driven case suggested by e05. Fewer background flows mean a burstier link.
Run from the repo root:  uv run python studies/s05-risk-aware-pd/experiments/e02-des/sweep_links.py
Development DES: not paper numbers.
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

SPEEDS = (0.4, 1.25, 5.0, 12.5, 50.0)          # GB/s: measured fallback, 10 GbE, 40 Gb, 100 Gb, 400 Gb/NVLink-class
CASES = (("N0", 1.0), ("N2", 1.0), ("N3", 1.0), ("N5", 1.0), ("N5", 4.0), ("N5", 16.0))
LOADS = (0.6, 0.9)
POLS = ("B3", "B4", "RAPD")
SEEDS = range(1, 11)
N = 3000
KV_KB = 58.0


def calibrate(speed, bg):
    des.PF_A, des.PF_B, des.OVH, des.TD = 30.0, 0.150, 125.0, 28.0
    des.SHARE_EXP, des.BG_MEAN, des.TIGHT_K = 0.6, bg, 0.8
    des.T_NOM = des.REF * KV_KB * 1e3 / 1e9 / speed * 1000   # ms per 1024 tokens


def one(job):
    speed, regime, bg, load, policy, seed = job
    calibrate(speed, bg)
    w = des.make_workload(seed, N, load, regime)
    r = des.simulate(w, policy, "T1", mc_seed=1000 + seed)
    t = des.T_NOM * w.tokens / des.REF
    share = float(np.mean(t / (des.prefill_ms(w.tokens) + des.OVH + t)))
    return dict(speed=speed, regime=regime, bg=bg, load=load, policy=policy, seed=seed, attainment=r["attainment"],
                remote=r["share"]["remote"], colocated=r["share"]["colocated"], nominal_share=share)


def main():
    jobs = [(sp, rg, bg, ld, p, s) for sp in SPEEDS for rg, bg in CASES for ld in LOADS for p in POLS for s in SEEDS]
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(one, jobs, chunksize=16))
    cell = {}
    for r in rows:
        cell.setdefault((r["speed"], r["regime"], r["bg"], r["load"]), {}).setdefault(r["policy"], {})[r["seed"]] = r
    rng = np.random.default_rng(0)
    summary = []
    for key, pol in sorted(cell.items()):
        seeds = sorted(pol["RAPD"])
        row = dict(speed=key[0], regime=key[1], bg=key[2], load=key[3], nominal_share=pol["RAPD"][seeds[0]]["nominal_share"],
                   mean={p: float(np.mean([pol[p][s]["attainment"] for s in seeds])) for p in pol})
        for b in ("B3", "B4"):
            d = np.array([pol["RAPD"][s]["attainment"] - pol[b][s]["attainment"] for s in seeds])
            bm = rng.choice(d, (2000, len(d))).mean(1)
            row[f"rapd_minus_{b}"] = dict(mean=float(d.mean()), lo=float(np.quantile(bm, .025)), hi=float(np.quantile(bm, .975)))
        summary.append(row)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip())
    Path("results/s05-risk-aware-pd/e02-des/links-v3.json").write_text(json.dumps(dict(
        purpose="development DES calibrated on e04/e05; not paper numbers", commit=commit, dirty=dirty, n=N, seeds=len(SEEDS),
        calibration=dict(PF_A=30.0, PF_B=0.150, OVH=125.0, TD=28.0, SHARE_EXP=0.6, KV_KB=KV_KB, TIGHT_K=0.8),
        summary=summary, rows=rows), indent=1))
    for load in LOADS:
        print(f"\nload {load}: B3 attainment | RAPD - B3 (points) [95% CI]")
        print("speed GB/s  share  " + "  ".join(f"{rg+('/bg'+str(int(bg)) if rg=='N5' else ''):>22}" for rg, bg in CASES))
        for sp in SPEEDS:
            cs = [next(s for s in summary if (s["speed"], s["regime"], s["bg"], s["load"]) == (sp, rg, bg, load)) for rg, bg in CASES]
            print(f"{sp:9.2f}  {cs[0]['nominal_share']*100:4.1f}%  " + "  ".join(
                f"{c['mean']['B3']:.2f} {100*c['rapd_minus_B3']['mean']:+5.1f} [{100*c['rapd_minus_B3']['lo']:+.1f},{100*c['rapd_minus_B3']['hi']:+.1f}]" for c in cs))


if __name__ == "__main__":
    main()
