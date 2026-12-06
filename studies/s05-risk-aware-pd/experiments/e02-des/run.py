"""e02 v1 sweep: policies x regimes x loads x seeds, paired on common workloads.

Run from the repo root:  uv run python studies/s05-risk-aware-pd/experiments/e02-des/run.py
Writes results/s05-risk-aware-pd/e02-des/v1.json and prints a summary. Development DES: not paper numbers.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import des  # noqa: E402


def one(job):
    regime, load, contract, policy, seed, n = job
    w = des.make_workload(seed, n, load, regime)
    r = des.simulate(w, policy, contract, mc_seed=1000 + seed)
    r.pop("paths"); r.pop("xfer_ends")
    return dict(regime=regime, load=load, contract=contract, policy=policy, seed=seed, **r)


def boot_ci(d, rng, b=2000):
    d = np.asarray(d)
    means = rng.choice(d, (b, len(d))).mean(1)
    return float(d.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--loads", type=float, nargs="+", default=[0.6, 0.9])
    ap.add_argument("--contracts", nargs="+", default=["T1"])
    ap.add_argument("--out", default="results/s05-risk-aware-pd/e02-des/v2.json")
    a = ap.parse_args()
    jobs = [(rg, ld, c, p, s, a.n) for rg in des.REGIMES for ld in a.loads for c in a.contracts
            for p in des.POLICIES for s in range(1, a.seeds + 1)]
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(one, jobs, chunksize=8))

    key = lambda r: (r["regime"], r["load"], r["contract"])
    att = {}
    for r in rows:
        att.setdefault(key(r), {}).setdefault(r["policy"], {})[r["seed"]] = r["attainment"]
    rng = np.random.default_rng(0)
    summary = []
    print(f"{'regime':6} {'load':4} " + " ".join(f"{p:>7}" for p in des.POLICIES) + "   RAPD-best_baseline [95% CI]")
    for k in sorted(att):
        pol = att[k]
        mean = {p: float(np.mean(list(pol[p].values()))) for p in pol}
        base = max((p for p in pol if p not in ("RAPD", "RAPDc", "Pmin", "oracle")), key=mean.get)
        seeds = sorted(pol["RAPD"])
        diff = {p: boot_ci([pol["RAPD"][s] - pol[p][s] for s in seeds], rng) for p in pol if p != "RAPD"}
        summary.append(dict(regime=k[0], load=k[1], contract=k[2], mean=mean, best_baseline=base,
                            rapd_minus={p: dict(mean=v[0], lo=v[1], hi=v[2]) for p, v in diff.items()}))
        d = diff[base]
        print(f"{k[0]:6} {k[1]:<4} " + " ".join(f"{mean[p]:7.3f}" for p in des.POLICIES)
              + f"   vs {base}: {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]")

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True).stdout.strip())
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(
        purpose="development DES, parameters loosely based on e03; not paper numbers",
        commit=commit, dirty=dirty, n=a.n, seeds=a.seeds, loads=a.loads, contracts=a.contracts,
        params={k: getattr(des, k) for k in ("REF", "T_NOM", "OVH", "TD", "BETA_D", "D_CAP", "C_BASE",
                                             "C_SLOPE", "C_CAP", "SD_FACTOR", "TIGHT_K", "LOOSE_K")},
        summary=summary, rows=rows), indent=1))


if __name__ == "__main__":
    main()
