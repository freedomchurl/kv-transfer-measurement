"""e02 v1: small DES for per-request P/D path routing under variable KV-transfer time.

Fixed pool, one decision per request at arrival:
  colocated : prefill + decode on worker C (no transfer; decode slows as C fills up)
  local     : prefill on P -> stable link -> decode worker D1
  remote    : prefill on P -> regime-dependent link -> decode worker D2
Timing contract T1 (measured for vLLM 0.34 + NIXL in e03): the first token waits for the transfer.
T2 (first token from the prefill node) is kept as a sensitivity option.

A split path pays a fixed P/D overhead plus a size-dependent transfer whose per-unit time is random.
Concurrent transfers on a link share it: a transfer that starts while n others are in flight takes
(1 + n) times longer (sharing is evaluated at start; later arrivals do not slow earlier transfers).

Parameters are loosely based on e03 (Qwen2.5-1.5B on RTX 3090). Development DES: not paper numbers.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

REF = 1024                 # tokens per transfer "unit"
T_NOM = 25.0               # ms, nominal transfer time for REF tokens (also the cold-start prior)
OVH = 30.0                 # ms, fixed P/D overhead on split paths (second hop, decode-side scheduling)
TD = 12.0                  # ms, base decode step
BETA_D, D_CAP = 0.3, 32    # decode slowdown on D workers
C_BASE, C_SLOPE, C_CAP = 0.2, 0.6, 8   # colocated decode slowdown: TD*(1 + C_BASE + C_SLOPE*active/C_CAP)
SD_FACTOR = 1.5            # TPOT SLO = SD_FACTOR * TD
TIGHT_K, LOOSE_K = 0.8, 2.5
PF_A, PF_B = 10.0, 0.07   # prefill ms = PF_A + PF_B * tokens
SHARE_EXP = 1.0            # a transfer overlapping n others takes (1 + n) ** SHARE_EXP times longer
EPS = None                 # M0/M1: empirical multiplicative residuals of transfer time, mean 1 (set by sweep_measured.py)
BG_MEAN = 16.0             # N5: mean number of background flows on the remote link
REGIMES = ("N0", "N1", "N2", "N3", "N4")   # N5 (background cross-traffic) is used by sweep_links.py
POLICIES = ("B0", "B0pool", "B1", "B1b", "B2", "B3", "B4", "B4+", "B5a", "B5b", "Pmin", "RAPD", "RAPDc", "oracle")
N_POOL = 4                 # B0pool: colocated workers, equal to the GPUs of the hybrid pool (C, P, D1, D2)
P_HOPELESS, P_TIE = 0.5, 0.02   # RAPD rule: best-effort threshold and probability tie width
PATHS = ("colocated", "local", "remote")


def prefill_ms(tokens):
    return PF_A + PF_B * tokens


@dataclass
class Workload:
    arr: np.ndarray
    tokens: np.ndarray
    out: np.ndarray
    s_f: np.ndarray
    s_d: np.ndarray
    tight: np.ndarray
    u: dict            # per-link uniform draws, one per request (common random numbers)
    net: dict          # exogenous network timeline for the remote link


def make_workload(seed: int, n: int, load: float, regime: str) -> Workload:
    rng = np.random.default_rng(seed)
    tokens = np.clip(rng.lognormal(np.log(1024), 0.6, n), 256, 4096).astype(int)
    out = rng.integers(64, 257, n)
    rate = load / prefill_ms(tokens).mean()            # load relative to prefill worker P alone
    arr = np.cumsum(rng.exponential(1 / rate, n))
    tight = rng.random(n) < 0.5
    k = np.where(tight, TIGHT_K, LOOSE_K)
    s_f = 1.15 * prefill_ms(tokens) + OVH + TD + k * T_NOM * tokens / REF
    u = {"local": rng.random(n), "remote": rng.random(n)}
    nrng = np.random.default_rng(10_000 + seed)        # network seed is separate from the workload seed
    horizon = arr[-1] * 1.2 + 10_000
    net = {"regime": regime}
    if regime == "N3":                                 # Markov good/bad, stationary bad share 1/7
        t, state, edges, states = 0.0, 0, [0.0], [0]
        while t < horizon:
            t += nrng.exponential(6000.0 if state == 0 else 1000.0)
            state = 1 - state
            edges.append(t)
            states.append(state)
        net.update(edges=np.array(edges), states=np.array(states))
    if regime == "N5":                                 # background flows from other tenants: birth-death count
        t, cnt, edges, counts = 0.0, int(nrng.poisson(BG_MEAN)), [0.0], []
        counts.append(cnt)
        hold = 2000.0                                  # mean flow lifetime, ms
        while t < horizon:
            rate = BG_MEAN / hold + cnt / hold         # arrivals + departures
            t += nrng.exponential(1 / rate)
            cnt += 1 if nrng.random() < (BG_MEAN / hold) / rate else -1
            cnt = max(cnt, 0)
            edges.append(t); counts.append(cnt)
        ks = np.arange(0, int(BG_MEAN * 6 + 30))                 # stationary count is Poisson(BG_MEAN)
        logp = ks * np.log(BG_MEAN) - BG_MEAN - np.array([np.sum(np.log(np.arange(1, k + 1))) for k in ks])
        norm = float(np.sum(np.exp(logp) * (1 + ks) ** SHARE_EXP))  # E[(1 + bg) ** SHARE_EXP]
        net.update(edges=np.array(edges), counts=np.array(counts), norm=norm)
    if regime == "N4":                                 # degradation window in the middle 20%
        net.update(win=(0.4 * arr[-1], 0.6 * arr[-1]))
    return Workload(arr, tokens, out, s_f, np.full(n, SD_FACTOR * TD), tight, u, net)


def unit_time(link: str, t: float, u: float, net: dict) -> float:
    """Realized per-unit transfer time (ms) for a transfer starting at t. Exogenous: no policy input."""
    jitter = float(np.exp(0.1 * (2 * u - 1)))          # small bounded jitter on every link
    r = net["regime"]
    if r in ("M0", "M1") and (link == "remote" or r == "M0"):
        # measured residuals (e09): duration / (alone median x overlap), rescaled to mean 1; u indexes the sample
        return T_NOM * float(EPS[min(int(u * len(EPS)), len(EPS) - 1)])
    if link == "local":
        return T_NOM * jitter
    if r == "N0":
        return T_NOM * jitter
    if r == "N1":                                      # stable but slower mean
        return 2.0 * T_NOM * jitter
    if r == "N2":                                      # same mean as local, long tail
        slow = (1 - 0.94 * 0.5) / 0.06
        return T_NOM * (slow if u < 0.06 else 0.5)
    if r == "N3":                                      # time-correlated good/bad, mean = T_NOM
        bad = net["states"][np.searchsorted(net["edges"], t, side="right") - 1]
        return T_NOM * (4.0 if bad else 0.5) * jitter
    if r == "N4":                                      # faster than local, except inside the window
        lo, hi = net["win"]
        return T_NOM * (6.0 if lo <= t < hi else 0.5) * jitter
    if r == "N5":                                      # same link speed, shared with background flows
        bg = net["counts"][np.searchsorted(net["edges"], t, side="right") - 1]
        return T_NOM * (1 + bg) ** SHARE_EXP / net["norm"] * jitter   # mean equal to the local link
    raise ValueError(r)


def cvar(z: np.ndarray, alpha: float = 0.95) -> float:
    q = np.quantile(z, alpha)
    tail = z[z >= q]
    return float(tail.mean()) if len(tail) else float(q)


def simulate(w: Workload, policy: str, contract: str = "T1", mc_seed: int = 0, m: int = 128,
             hist_w: int = 200, alpha_kairos: float = 1.0, lam: float = 1.0, est: str = "v2") -> dict:
    """est="v1": share estimated from transfers in flight at arrival (first version, kept for ablation).
    est="v2": history holds true per-unit times and the share is predicted at the transfer's start time."""
    n = len(w.arr)
    rng = np.random.default_rng(mc_seed)
    p_free = 0.0
    n_c = N_POOL if policy == "B0pool" else 1          # B0pool: every GPU is a colocated worker
    c_free_k = [0.0] * n_c
    dec_c = [[] for _ in range(n_c)]                   # decode end times per colocated worker
    xfers = {"local": [], "remote": []}      # (start, end, unit as the router infers it, est. end) per transfer
    dec_ends = {p: [] for p in PATHS}
    ttft, tpot, gap = np.zeros(n), np.zeros(n), np.zeros(n)
    paths, ends = [], np.zeros(n)

    for i in range(n):
        t, L, O = w.arr[i], int(w.tokens[i]), int(w.out[i])
        s_f, s_d = w.s_f[i], w.s_d[i]
        pf, ratio = prefill_ms(L), L / REF

        def active(path, at):
            return sum(1 for e in dec_ends[path] if e > at)

        # ---- arrival-time state (identical for every policy) ----
        def colo(k):
            st = max(t, c_free_k[k])
            tp = TD * (1 + C_BASE + C_SLOPE * min(sum(1 for e in dec_c[k] if e > t), C_CAP) / C_CAP)
            return st + pf + tp - t, st, tp
        kc = min(range(n_c), key=lambda k: colo(k)[0])   # earliest first token (n_c = 1: worker C)
        ttft_c, c_start, tpot_c = colo(kc)
        p_done = max(t, p_free) + pf
        hist, infl, tpot_s = {}, {}, {}
        for lk in ("local", "remote"):
            h = [x for (_, e, x, _) in xfers[lk] if e <= t][-hist_w:]   # completed transfers only
            hist[lk] = np.asarray(h if h else [T_NOM])                   # cold start: nominal prior
            if est == "v1":
                infl[lk] = sum(1 for (s, e, _, _) in xfers[lk] if e > t)  # dispatched, not finished at t
            else:
                # Transfers expected to overlap this one's start (p_done). A finished transfer's end is known;
                # an unfinished one is judged by the end estimated when it was dispatched (no future data).
                infl[lk] = sum(1 for (s, e, _, ee) in xfers[lk]
                               if s <= p_done and (e if e <= t else ee) > p_done)
            tpot_s[lk] = TD * (1 + BETA_D * min(active(lk, t), D_CAP) / D_CAP)

        def split_z(lk, unit):
            """SLO-normalized outcome of a split path for given per-unit transfer time(s)."""
            xfer = np.asarray(unit) * ratio * (1 + infl[lk]) ** SHARE_EXP
            if contract == "T1":
                tt = p_done + OVH + xfer + tpot_s[lk] - t
                tp = np.full_like(xfer, tpot_s[lk], dtype=float)
            else:
                tt = np.full_like(xfer, p_done - t, dtype=float)
                tp = ((OVH + xfer + tpot_s[lk]) + (O - 2) * tpot_s[lk]) / (O - 1)
            return np.maximum(tt / s_f, tp / s_d), tt

        z_c = max(ttft_c / s_f, tpot_c / s_d)

        # ---- policy ----
        if policy in ("B0", "B0pool"):
            path = "colocated"
        elif policy == "B1":
            path = "local"
        elif policy == "B1b":                                            # always split, better link (nominal)
            path = min(("local", "remote"), key=lambda lk: float(split_z(lk, T_NOM)[0]))
        elif policy in ("B2", "B3", "B4+", "B5b"):
            unit_of = {"B2": lambda lk: T_NOM,                               # queue-aware, nominal link cost
                   "B3": lambda lk: hist[lk].mean(),                     # mean network-aware
                   "B5b": lambda lk: hist[lk].mean(),                    # NetKV-style cost (point estimate)
                   "B4+": lambda lk: np.quantile(hist[lk], 0.95)}[policy]  # NetKV cost + empirical quantile
            cand = {}
            for lk in ("local", "remote"):
                z, tt = split_z(lk, unit_of(lk))
                cand[lk] = float(tt) if policy in ("B5b", "B4+") else float(z)   # latency cost vs SLO ratio
            cand["colocated"] = ttft_c if policy in ("B5b", "B4+") else z_c
            if policy in ("B5b", "B4+") and tpot_c > s_d:                # do not deflect onto a saturated C
                cand.pop("colocated")
            path = min(cand, key=cand.get)
        elif policy == "B5a":                                            # Kairos-style deflection rule
            tt = {lk: float(split_z(lk, hist[lk].mean())[1]) for lk in ("local", "remote")}
            best = min(tt, key=tt.get)
            path = "colocated" if (tpot_c <= s_d and ttft_c < alpha_kairos * tt[best]) else best
        elif policy in ("B4", "Pmin", "RAPD", "RAPDc"):
            zs = {lk: split_z(lk, rng.choice(hist[lk], m))[0] for lk in ("local", "remote")}
            zs["colocated"] = np.full(m, z_c)
            if policy == "B4":
                path = min(zs, key=lambda a: np.quantile(zs[a], 0.95))
            elif policy == "Pmin":                                       # first RAPD rule, kept as an ablation
                path = min(zs, key=lambda a: ((zs[a] > 1).mean(), zs[a].mean()))
            elif policy == "RAPD":
                pv = {a: float((zs[a] > 1).mean()) for a in zs}
                pmin = min(pv.values())
                if pmin >= P_HOPELESS:                                   # nothing is likely to meet the SLO:
                    path = min(zs, key=lambda a: zs[a].mean())           # best effort, limit the damage
                else:                                                    # near-equal probabilities are ties
                    path = min((a for a in zs if pv[a] <= pmin + P_TIE), key=lambda a: zs[a].mean())
            else:
                path = min(zs, key=lambda a: (zs[a] > 1).mean() + lam * cvar(np.maximum(0, zs[a] - 1)))
        elif policy == "oracle":                                         # diagnostic: sees this request's draw
            zs = {"colocated": z_c}
            for lk in ("local", "remote"):
                zs[lk] = float(split_z(lk, unit_time(lk, p_done, w.u[lk][i], w.net))[0])
            path = min(zs, key=zs.get)
        else:
            raise ValueError(policy)

        # ---- realize ----
        if path == "colocated":
            c_free_k[kc] = c_start + pf
            first = c_start + pf + tpot_c
            g, tp_real = tpot_c, tpot_c
            end = first + (O - 1) * tpot_c
        else:
            p_free = p_done
            unit = unit_time(path, p_done, w.u[path][i], w.net)
            share = 1 + sum(1 for (s, e, _, _) in xfers[path] if s <= p_done < e)
            x_end = p_done + OVH + unit * ratio * share ** SHARE_EXP
            if est == "v1":
                seen = unit * (share / (1 + infl[path])) ** SHARE_EXP                   # duration / (ratio * assumed share)
            else:
                seen = unit                                              # duration / (ratio * share at start)
            est_end = p_done + OVH + float(hist[path].mean()) * ratio * (1 + infl[path]) ** SHARE_EXP
            xfers[path].append((p_done, x_end, seen, est_end))
            tp_real = TD * (1 + BETA_D * min(active(path, x_end), D_CAP) / D_CAP)
            tok2 = x_end + tp_real
            if contract == "T1":
                first, g = tok2, tp_real
            else:
                first, g = p_done, tok2 - p_done
            end = tok2 + (O - 2) * tp_real
        dec_ends[path].append(end)
        if path == "colocated":
            dec_c[kc].append(end)
        ends[i] = end
        ttft[i] = first - t
        tpot[i] = (end - first) / (O - 1)
        gap[i] = g
        paths.append(path)

    ok = (ttft <= w.s_f) & (tpot <= w.s_d)
    paths_a = np.array(paths)
    window_s = (w.arr[-1] - w.arr[0]) / 1000
    return {
        "attainment": float(ok.mean()),
        "attain_tight": float(ok[w.tight].mean()),
        "attain_loose": float(ok[~w.tight].mean()),
        "goodput_rps": float(ok.sum() / window_s),
        "ttft_p50_ms": float(np.quantile(ttft, 0.5)),
        "ttft_p99_ms": float(np.quantile(ttft, 0.99)),
        "share": {p: float((paths_a == p).mean()) for p in PATHS},
        "paths": paths,
        "xfer_ends": {lk: [e for (_, e, _, _) in xfers[lk]] for lk in xfers},
    }
