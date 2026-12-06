"""e02 v1 sweep: where does the transfer term matter?

Varies the nominal transfer time per 1024 tokens (T_NOM: larger KV or slower link) and the tight-class
TTFT allowance (TIGHT_K), and reports RAPD minus the mean policy B3 and the quantile policy B4.
Run from the repo root:
  uv run python studies/s05-risk-aware-pd/experiments/e02-des/sweep_transfer_share.py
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

T_NOMS = (12.5, 25.0, 50.0, 100.0, 200.0)
TIGHT_KS = (0.5, 0.8, 1.2)
REGIMES = ("N0", "N2", "N3", "N4")
LOADS = (0.6, 0.9)
POLS = ("B3", "B4", "Pmin", "RAPD", "RAPDc")
SEEDS = range(1, 11)
N = 3000


def one(job):
    t_nom, k, regime, load, policy, seed = job
    des.T_NOM, des.TIGHT_K = t_nom, k          # module-level parameters, set per worker call
    w = des.make_workload(seed, N, load, regime)
    r = des.simulate(w, policy, "T1", mc_seed=1000 + seed)
    xfer_share = float(np.mean(t_nom * w.tokens / des.REF / (des.prefill_ms(w.tokens) + des.OVH + t_nom * w.tokens / des.REF)))
    return dict(t_nom=t_nom, tight_k=k, regime=regime, load=load, policy=policy, seed=seed,
                attainment=r["attainment"], attain_tight=r["attain_tight"], remote=r["share"]["remote"],
                colocated=r["share"]["colocated"], xfer_share=xfer_share)


def main():
    jobs = [(t, k, rg, ld, p, s) for t in T_NOMS for k in TIGHT_KS for rg in REGIMES for ld in LOADS
            for p in POLS for s in SEEDS]
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(one, jobs, chunksize=16))
    cell = {}
    for r in rows:
        cell.setdefault((r["t_nom"], r["tight_k"], r["regime"], r["load"]), {}).setdefault(r["policy"], {})[r["seed"]] = r
    rng = np.random.default_rng(0)
    summary = []
    for key, pol in sorted(cell.items()):
        seeds = sorted(pol["RAPD"])
        row = dict(t_nom=key[0], tight_k=key[1], regime=key[2], load=key[3],
                   xfer_share=pol["RAPD"][seeds[0]]["xfer_share"],
                   mean={p: float(np.mean([pol[p][s]["attainment"] for s in seeds])) for p in pol})
        for b in ("B3", "B4"):
            d = np.array([pol["RAPD"][s]["attainment"] - pol[b][s]["attainment"] for s in seeds])
            bm = rng.choice(d, (2000, len(d))).mean(1)
            row[f"rapd_minus_{b}"] = dict(mean=float(d.mean()), lo=float(np.quantile(bm, .025)), hi=float(np.quantile(bm, .975)))
        row["rapdc_minus_B3"] = float(np.mean([pol["RAPDc"][s]["attainment"] - pol["B3"][s]["attainment"] for s in seeds]))
        summary.append(row)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip())
    out = Path("results/s05-risk-aware-pd/e02-des/transfer-share-v2.json")
    out.write_text(json.dumps(dict(purpose="development DES; not paper numbers", commit=commit, dirty=dirty, n=N,
                                   seeds=len(SEEDS), summary=summary, rows=rows), indent=1))
    for load in LOADS:
        for k in TIGHT_KS:
            print(f"\nload {load}, tight_k {k}: RAPD - B3 (RAPD - B4), attainment points")
            print("T_NOM  share  " + "  ".join(f"{rg:>15}" for rg in REGIMES))
            for t in T_NOMS:
                cells = [next(s for s in summary if (s["t_nom"], s["tight_k"], s["regime"], s["load"]) == (t, k, rg, load)) for rg in REGIMES]
                print(f"{t:5.1f}  {cells[0]['xfer_share']:.2f}   " + "  ".join(
                    f"{100*c['rapd_minus_B3']['mean']:+6.1f} ({100*c['rapd_minus_B4']['mean']:+5.1f})" for c in cells))


if __name__ == "__main__":
    main()
