"""e02 (first pass): small DES comparing two client timing contracts for KV transfer.

Paths per request (decided once, at arrival):
  colocated : prefill + decode on worker C (decode slowed by interference)
  local     : prefill on P, KV over a stable link to decode worker D1
  remote    : prefill on P, KV over a long-tail link to decode worker D2
Both links have the SAME mean transfer time per KB of KV (regime N2) or are both stable (N0).

Timing contracts:
  T1 "first token after transfer": TTFT = prefill + link wait + transfer + one decode step
  T2 "first token from prefill":   TTFT ends at prefill; the transfer shows up as the gap
                                   between token 1 and token 2 (and is diluted in mean TPOT)

Policies see only arrival-time information: known deterministic prefill/queue state of P and C,
the number and sizes of transfers already dispatched to each link, and the history of COMPLETED
transfers on each link. No future samples, no output length beyond its class mean.
  static : always local split
  B3     : min max(E[TTFT]/s_f, E[TPOT]/s_d) using mean transfer
  B4     : min 95th percentile of z = max(TTFT/s_f, TPOT/s_d)
  RAPD   : min P(z > 1) (joint SLO violation probability), tie -> min E[z]

Development DES, synthetic parameters. Not paper numbers.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

REF_TOKENS = 1024
T_MEAN_MS = 10.0          # mean transfer time for REF_TOKENS on both links
TAIL_P, FAST_MS = 0.06, 5.0
SLOW_MS = (T_MEAN_MS - (1 - TAIL_P) * FAST_MS) / TAIL_P  # keeps the mean at T_MEAN_MS
TD_MS = 20.0              # base decode step
GAMMA_COLO = 0.6          # colocated decode slowdown
BETA_D = 0.3              # decode slowdown at full batch
D_CAP = 32
GAP_SLO_FACTOR = 3.0      # first-gap "stall" threshold = factor * s_d


def prefill_ms(tokens):
    return 8.0 + 0.045 * tokens


def unit_sample(link, u):
    """Per-REF_TOKENS transfer time for a uniform draw u (common random numbers across policies)."""
    if link == "stable":
        return np.full_like(u, T_MEAN_MS, dtype=float)
    return np.where(u < TAIL_P, SLOW_MS, FAST_MS)


def make_workload(rng, n, load):
    tokens = np.clip(rng.lognormal(np.log(1024), 0.6, n), 256, 4096).astype(int)
    out = rng.integers(64, 257, n)
    mean_service = prefill_ms(tokens).mean()
    rate_per_ms = load / mean_service           # load relative to prefill worker P capacity
    arrivals = np.cumsum(rng.exponential(1 / rate_per_ms, n))
    k = np.where(rng.random(n) < 0.5, 0.8, 2.5)   # tight vs loose transfer allowance class
    t_ref = T_MEAN_MS * tokens / REF_TOKENS
    s_f = 1.10 * prefill_ms(tokens) + TD_MS + k * t_ref
    s_d = 1.5 * TD_MS
    u_local, u_remote = rng.random(n), rng.random(n)
    return dict(tokens=tokens, out=out, arr=arrivals, s_f=s_f, s_d=np.full(n, s_d),
                u={"local": u_local, "remote": u_remote})


def simulate(w, policy, regime, contract, rng_mc, m=256, hist_w=200):
    n = len(w["arr"])
    links = {"local": "stable", "remote": "stable" if regime == "N0" else "tail"}
    p_free = c_free = 0.0
    link_free = {"local": 0.0, "remote": 0.0}
    dispatched = {"local": [], "remote": []}      # (end_time, size_ratio, unit_ms)
    dec_ends = {"local": [], "remote": [], "colocated": []}
    res = dict(ttft=np.zeros(n), tpot=np.zeros(n), gap=np.zeros(n), path=[])
    for i in range(n):
        t, L, O = w["arr"][i], w["tokens"][i], w["out"][i]
        s_f, s_d = w["s_f"][i], w["s_d"][i]
        pf = prefill_ms(L)
        ratio = L / REF_TOKENS

        def active(path, at):
            return sum(1 for e in dec_ends[path] if e > at)

        # --- candidate predictions (arrival-time information only) ---
        cand = {}
        c_start = max(t, c_free)
        tpot_c = TD_MS * (1 + GAMMA_COLO)
        ttft_c = c_start + pf + tpot_c - t
        cand["colocated"] = np.full(m, max(ttft_c / s_f, tpot_c / s_d))
        p_done = max(t, p_free) + pf
        for lk in ("local", "remote"):
            hist = [u for (e, _, u) in dispatched[lk] if e <= t][-hist_w:]
            if not hist:                         # cold start: prior = configured mean
                hist = [T_MEAN_MS]
            hist = np.asarray(hist)
            pending = [r for (e, r, _) in dispatched[lk] if e > t]
            q = sum(pending)
            if policy == "B3":
                xs = np.full(m, hist.mean())
                wait = np.full(m, q * hist.mean())
            else:
                xs = rng_mc.choice(hist, m)
                wait = (rng_mc.choice(hist, (m, len(pending))) * np.asarray(pending)).sum(1) if pending else np.zeros(m)
            start = np.maximum(p_done, t + wait)  # link wait estimated from pending work
            xfer = xs * ratio
            tpot = TD_MS * (1 + BETA_D * min(active(lk, p_done), D_CAP) / D_CAP)
            if contract == "T1":
                ttft = start + xfer + tpot - t
                tp = np.full(m, tpot)
            else:
                ttft = np.full(m, p_done - t)
                gap = start + xfer + tpot - p_done
                tp = (gap + (O - 2) * tpot) / (O - 1)
            cand[lk] = np.maximum(ttft / s_f, tp / s_d)
        if policy == "static":
            path = "local"
        elif policy == "B3":
            path = min(cand, key=lambda a: cand[a].mean())
        elif policy == "B4":
            path = min(cand, key=lambda a: np.quantile(cand[a], 0.95))
        else:
            path = min(cand, key=lambda a: ((cand[a] > 1).mean(), cand[a].mean()))

        # --- realize with common random numbers ---
        if path == "colocated":
            start = max(t, c_free)
            c_free = start + pf
            tpot = TD_MS * (1 + GAMMA_COLO)
            first = start + pf + tpot
            gap = tpot
            end = first + (O - 1) * tpot
        else:
            p_start = max(t, p_free)
            p_free = p_done = p_start + pf
            unit = float(unit_sample(links[path], np.array([w["u"][path][i]]))[0])
            x_start = max(p_done, link_free[path])
            x_end = x_start + unit * ratio
            link_free[path] = x_end
            dispatched[path].append((x_end, ratio, unit))
            tpot = TD_MS * (1 + BETA_D * min(active(path, x_end), D_CAP) / D_CAP)
            tok2 = x_end + tpot
            if contract == "T1":
                first, gap = tok2, tpot
            else:
                first, gap = p_done, tok2 - p_done
            end = tok2 + (O - 2) * tpot
        dec_ends[path].append(end)
        res["ttft"][i] = first - t
        res["tpot"][i] = (end - first) / (O - 1)
        res["gap"][i] = gap
        res["path"].append(path)
    ok = (res["ttft"] <= w["s_f"]) & (res["tpot"] <= w["s_d"])
    stall = res["gap"] > GAP_SLO_FACTOR * w["s_d"]
    paths = np.array(res["path"])
    tight = np.isclose(w["s_f"], 1.10 * prefill_ms(w["tokens"]) + TD_MS + 0.8 * T_MEAN_MS * w["tokens"] / REF_TOKENS)
    window_s = (w["arr"][-1] - w["arr"][0]) / 1000
    return {
        "attainment": float(ok.mean()),
        "goodput_rps": float(ok.sum() / window_s),
        "ttft_p99_ms": float(np.quantile(res["ttft"], 0.99)),
        "first_gap_p99_ms": float(np.quantile(res["gap"], 0.99)),
        "stall_rate": float(stall.mean()),
        "share": {p: float((paths == p).mean()) for p in ("colocated", "local", "remote")},
        "remote_share_tight": float((paths[tight] == "remote").mean()),
        "remote_share_loose": float((paths[~tight] == "remote").mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--out", default="results/s05-risk-aware-pd/e02-des/timing-contracts.json")
    a = ap.parse_args()
    rows = []
    for regime in ("N0", "N2"):
        for load in (0.5, 0.8):
            for contract in ("T1", "T2"):
                for policy in ("static", "B3", "B4", "RAPD"):
                    for seed in a.seeds:
                        w = make_workload(np.random.default_rng(seed), a.n, load)
                        r = simulate(w, policy, regime, contract, np.random.default_rng(1000 + seed))
                        rows.append(dict(regime=regime, load=load, contract=contract, policy=policy, seed=seed, **r))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip())
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(
        purpose="development DES, synthetic parameters; not paper numbers",
        commit=commit, dirty=dirty, n=a.n, seeds=a.seeds,
        params=dict(T_MEAN_MS=T_MEAN_MS, TAIL_P=TAIL_P, FAST_MS=FAST_MS, SLOW_MS=SLOW_MS, TD_MS=TD_MS,
                    GAMMA_COLO=GAMMA_COLO, BETA_D=BETA_D, tight_k=0.8, loose_k=2.5),
        rows=rows), indent=1))
    # summary: mean over seeds
    import pandas as pd
    df = pd.DataFrame(rows)
    g = df.groupby(["regime", "load", "contract", "policy"], sort=False)
    s = g[["attainment", "ttft_p99_ms", "first_gap_p99_ms", "stall_rate", "remote_share_tight", "remote_share_loose"]].mean()
    s["attain_sd"] = g["attainment"].std()
    pd.set_option("display.width", 200)
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
