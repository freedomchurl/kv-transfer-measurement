# e02 · Small DES for per-request P/D path routing

Two stages: **v1** (2026-11-30, current) below, then the **v0** first pass on timing contracts.

## v1 (2026-11-30): regimes N0–N4, link sharing, baselines B0–B5

Run from the repo root (about 1 min on the Mac mini, 12 cores, cost USD 0):
`uv run python studies/s05-risk-aware-pd/experiments/e02-des/run.py` → `results/s05-risk-aware-pd/e02-des/v1.json` (commit 461640f, clean tree).
Tests: `uv run pytest studies/s05-risk-aware-pd/experiments/e02-des/test_des.py` (determinism, no future information, regime sanity; 42 pass).
Files: `des.py` (model and policies), `run.py` (paired sweep, bootstrap CI), `test_des.py`.
Development DES with parameters loosely based on e03; **not paper numbers**.

### Model
- Contract T1 (measured in e03). A split path pays a fixed 30 ms P/D overhead plus a size-dependent transfer.
- Link sharing: a transfer starting while n others are in flight takes (1 + n)× longer.
- Remote-link regimes, local link always stable: N0 identical; N1 stable but 2× slower; N2 same mean, long tail; N3 Markov good/bad (mean equal); N4 faster than local except a degradation window.
- Colocated worker C slows its decode as it fills, so it is a real but limited third path.
- Policies: B0 colocated only, B1 static local split, B2 queue-aware with nominal link cost, B3 mean of observed transfers, B4 95th percentile of the SLO ratio, B4+ NetKV-style latency cost with a 95th-percentile transfer, B5a Kairos-style deflection rule, B5b NetKV-style latency cost (point estimate), RAPD minimum joint violation probability, RAPDc RAPD + CVaR of the violation size, oracle (sees the request's own draw; a diagnostic, not an upper bound).
- 10 seeds × 4,000 requests, common random numbers, load relative to prefill worker P.

### Result: joint-SLO attainment, RAPD − baseline (mean over 10 seeds, 95% bootstrap CI)
| Regime | Load | B3 | B4 | RAPD | RAPDc | RAPD − B3 | RAPD − B4 |
|---|---|---|---|---|---|---|---|
| N0 (placebo) | 0.6 | 0.735 | 0.732 | 0.736 | 0.758 | +0.002 [−0.000, +0.004] | +0.005 |
| N0 (placebo) | 0.9 | 0.518 | 0.527 | 0.518 | 0.524 | −0.000 [−0.001, +0.001] | −0.009 |
| N1 | 0.6 | 0.692 | 0.644 | 0.712 | 0.719 | +0.020 [+0.018, +0.023] | +0.068 |
| N1 | 0.9 | 0.499 | 0.475 | 0.512 | 0.529 | +0.014 [+0.011, +0.015] | +0.038 |
| N2 | 0.6 | 0.731 | 0.688 | 0.747 | 0.743 | +0.016 [+0.010, +0.025] | +0.059 |
| N2 | 0.9 | 0.528 | 0.530 | 0.543 | 0.548 | +0.015 [+0.012, +0.018] | +0.013 |
| N3 | 0.6 | 0.710 | 0.676 | 0.739 | 0.746 | +0.029 [+0.027, +0.031] | +0.063 |
| N3 | 0.9 | 0.506 | 0.532 | 0.529 | 0.556 | +0.024 [+0.020, +0.027] | −0.003 |
| N4 | 0.6 | 0.718 | 0.705 | 0.742 | 0.754 | +0.024 [+0.021, +0.027] | +0.037 |
| N4 | 0.9 | 0.512 | 0.528 | 0.520 | 0.545 | +0.008 [+0.006, +0.011] | −0.008 |

### Reading
- **The effect is real but modest.** Against the mean policy B3, RAPD gains 1–3 points in every non-placebo regime and nothing in N0, as it should.
- **No single simple baseline is beaten everywhere.** At load 0.9 the quantile policy B4 ties or slightly beats RAPD in N0, N3 and N4 (−0.3 to −0.9 points). At load 0.6 B4 is clearly worse (−4 to −7 points). So "probability beats a quantile threshold" holds at moderate load only.
- **The CVaR variant needs care.** RAPDc beats RAPD in most cells, but it also gains +2.3 points in the placebo N0 at load 0.6, where there is no tail information to use. Part of its gain is therefore a load-balancing side effect of the score, not risk awareness. It must be compared against a placebo-corrected baseline before any claim.
- The latency-minimizing baselines (B4+, B5a, B5b) trail by 5–10 points because they minimize TTFT instead of the SLO ratio; a fair version should use the same SLO-normalized objective.
- B0 is not a fair colocated baseline here (one worker takes all traffic). It needs an equal-GPU colocated pool.
- The greedy oracle is below RAPD/RAPDc in some cells: per-request greedy choice is not system-optimal.

### What this means for I-1
The v0 gap (4–7 points) came from a setup built to expose the mechanism. With e03-like overheads and sharing, the gain shrinks to 1–3 points and depends on load. Before more engineering, find where the transfer term matters more: larger models and longer prompts (KV bytes grow), slower or cross-site links (N1/N6), and tighter TTFT budgets. If the gain stays near 1–3 points, I-1 becomes a characterization paper ("when does transfer-tail awareness matter"), which the brief already lists as an acceptable outcome (H4).

### Transfer-share sweep (2026-11-30)
`uv run python studies/s05-risk-aware-pd/experiments/e02-des/sweep_transfer_share.py` (about 3 min) → `results/s05-risk-aware-pd/e02-des/transfer-share.json` (commit 9797f68, clean tree).
T_NOM 12.5→200 ms per 1024 tokens (transfer share 10→63% of prefill + overhead + transfer), tight allowance 0.5/0.8/1.2, regimes N0/N2/N3/N4, loads 0.6/0.9, 10 seeds × 3,000 requests.

- RAPD − B3 grows with transfer share: +1–3 points at 10%, up to **+14–18 points at 30–46% and load 0.6** (tight allowance 0.5).
- The placebo N0 is not zero once the share is large (+3–5 points at load 0.6): part of the difference is a load-distribution side effect. Report placebo-corrected gains.
- **Saturated corner (load 0.9, T_NOM 200 ms): RAPD falls below B3 by up to 24 points, in N0 as well.** This is a policy failure under link saturation (suspected herding with the sharing multiplier), not a tail effect. Diagnose before any claim.
- B4 trails RAPD by 5–30 points from 18% share upward; it leads slightly (0.4–1.7 points) only at 10% share and load 0.9.

### v2 (2026-11-30): saturation failure diagnosed and fixed
Results: `results/s05-risk-aware-pd/e02-des/v2.json` and `transfer-share-v2.json` (commit 6ad33de, clean tree). The earlier `v1.json` and `transfer-share.json` are kept as the pre-fix record; **read the v1 and transfer-share sections above as superseded where they differ**.

Two separate causes, shown by a 2×2 ablation (cell: T_NOM 200 ms, load 0.9, tight allowance 1.2, N0, 4 seeds):

| Share estimator | B3 | Pmin (old rule) | RAPD (new rule) |
|---|---|---|---|
| v1 (in flight at arrival) | 0.465 | 0.226 | 0.466 |
| v2 (predicted at transfer start) | 0.396 | 0.400 | 0.397 |

1. **Decision rule.** Minimizing the violation probability alone breaks when every path is almost sure to violate: a 0.98 vs 1.00 difference picks a far worse path and congests the links further. New rule: if the smallest probability is ≥ 0.5, choose the smallest expected SLO ratio (best effort); otherwise treat probabilities within 0.02 as ties and break them by expected ratio. `Pmin` keeps the old rule as an ablation.
2. **Share estimation.** v1 normalized history by the transfers in flight at decision time, which differs from the share at the transfer's start once queues are long, so the history was distorted. v2 stores the true per-unit time and predicts the share at the planned start (`est="v1"` keeps the old estimator). A variable-shadowing bug found during this ablation (the name `est` reused inside the B2/B3/B4+/B5b branch) was fixed; it did not affect earlier results, which had no `est` switch.

After the fix (10 seeds):
- N0 placebo: RAPD − B3 within ±0.6 points in 29 of 30 sweep cells (one cell −2.4, unexplained).
- N1 (stable, slower): 0. The mean is enough.
- **N2 and N3: +3–4 points at the default setting, up to +10–18 points at 18–46% transfer share with a tight allowance.**
- N4 (degradation window): +2 points at the default, mostly near 0 at larger shares. Tracking the recent mean handles it. The earlier +13–16 was an artifact of the v1 estimator.
- Saturated corner (load 0.9, 200 ms): +2–3 points, or −3 to −5 points when the allowance is loose.
- RAPDc (CVaR) still gains +2.6 points in N0 at load 0.6: not used for claims.
- Absolute attainment in the saturated corner is lower under v2 for every policy (0.40 vs 0.47): v1's pessimistic share estimate happened to push more work to the colocated path. Congestion-aware admission is a separate question from tail awareness.

Tests: 46 pass (the no-future-information tests also cover `Pmin`).

### v3 (2026-11-30): calibrated parameters and link-speed sweep
`uv run python studies/s05-risk-aware-pd/experiments/e02-des/sweep_links.py` (about 80 s) → `results/s05-risk-aware-pd/e02-des/links-v3.json` (commit 9e5f5ac, clean tree).
Calibration from e04/e05 (Qwen2.5-7B on A40): prefill 30 + 0.150 ms/token, other P/D overhead 125 ms, decode step 28 ms, KV 58 KB/token, sharing exponent 0.6 (an approximation: transfer average ×3.4 at 8 clients, true overlap unobserved). `des.py` defaults are unchanged; the sweep sets these per run.
New regime **N5**: the remote link is shared with background flows (birth-death count, mean 1/4/16, lifetime 2 s), normalized to the same mean transfer time as the local link. This is the contention-driven variability suggested by e05. (A first, unnormalized N5 made the remote link uniformly slower, so no policy used it; that run was discarded.)

RAPD − B3 in attainment points, load 0.6 (load 0.9 is similar):

| Link speed | Nominal transfer share | N0 | N2 | N3 | N5 bg 1 | N5 bg 4 | N5 bg 16 |
|---|---|---|---|---|---|---|---|
| 0.4 GB/s (measured) | 32% | −0.3 | +9.2 | +9.4 | −0.6 | −0.7 | −0.6 |
| 1.25 GB/s (10 GbE) | 13% | 0.0 | +2.5 | +3.5 | +1.0 | +0.8 | −0.1 |
| 5 GB/s (40 Gb) | 3.7% | 0.0 | +1.6 | +1.9 | +0.1 | 0.0 | +0.1 |
| 12.5 GB/s (100 Gb) | 1.5% | 0.0 | +1.6 | +0.3 | 0.0 | 0.0 | −0.1 |
| 50 GB/s (400 Gb / NVLink-class) | 0.4% | 0.0 | +0.1 | +0.1 | 0.0 | 0.0 | 0.0 |

- **The gain needs both a slow link and a bimodal transfer-time distribution** (N2, N3). It is +8–9 points at 0.4 GB/s and fades to 0–2 points from 40 Gb upward.
- **Contention-like variability (N5) gives almost nothing** (at most +1.3 points, at 10 GbE with bursty background, load 0.9). A count of sharing flows moves the transfer time smoothly around its mean, and a policy tracking the recent mean follows it.
- The placebo N0 is zero at every speed.
- Limits: N5's background process is one simple model; heavier bursts (few very large flows) are not covered. Larger models and longer contexts raise the share at a given speed but were not swept here because their prefill times are unmeasured.

### v4 (2026-11-30): replay of the measured same-host residuals
`uv run python studies/s05-risk-aware-pd/experiments/e02-des/sweep_measured.py` → `results/s05-risk-aware-pd/e02-des/measured-v4.json` (clean tree).
Residual of a transfer = duration ÷ (median alone × time-averaged overlap), from e09's per-transfer logs (7B and 14B, 2+ clients; n = 144), rescaled to mean 1: coefficient of variation 0.30, p10 0.60, median 1.01, p90 1.34, max 2.16. It is unimodal.
Regimes: N0 control; M1 = remote link carries the residuals, local link stable; M0 = both links carry them. Calibrated parameters as in v3.

| Link speed | Regime | Load | B3 | B4 | RAPD | RAPD − B3 [95% CI] |
|---|---|---|---|---|---|---|
| 0.4 GB/s | M1 | 0.6 | 0.626 | 0.578 | 0.621 | −0.5 [−1.0, +0.0] |
| 0.4 GB/s | M1 | 0.9 | 0.452 | 0.444 | 0.454 | +0.3 [+0.1, +0.4] |
| 0.4 GB/s | M0 | 0.6 | 0.635 | 0.548 | 0.624 | −1.1 [−1.4, −0.8] |
| 0.4 GB/s | M0 | 0.9 | 0.461 | 0.481 | 0.462 | +0.1 [−0.1, +0.3] |
| 1.25 GB/s | M1 | 0.6 | 0.710 | 0.714 | 0.719 | +0.9 [+0.7, +1.1] |
| 1.25 GB/s | M1 | 0.9 | 0.481 | 0.494 | 0.491 | +1.0 [+0.8, +1.1] |
| 1.25 GB/s | M0 | 0.6 | 0.697 | 0.678 | 0.672 | −2.5 [−2.7, −2.2] |
| 1.25 GB/s | M0 | 0.9 | 0.471 | 0.490 | 0.469 | −0.2 [−0.3, −0.0] |

**With the measured spread, distribution-aware routing gives no benefit over mean tracking** (−2.5 to +1.0 points; N0 control within ±0.3). The measured residual distribution is wide but unimodal, and the mean captures what matters for the decision. This closes the open question left by e09 for this simulator: mean + in-flight count suffices on the same-host path too. Limits: residuals are pooled over two models and three concurrency levels and treated as independent draws.

Diagram page with the hypothesis, N0–N4 and the v2 tables: hub `docs/llm-serving/rapd-hypothesis-regimes.html`.

---

## v0 (first pass): timing contracts T1 vs T2

Run from the repo root: `uv run python studies/s05-risk-aware-pd/experiments/e02-des/timing_contracts_v0.py` (about 1 min on the Mac mini CPU, cost USD 0).
Output: `results/s05-risk-aware-pd/e02-des/timing-contracts.json` (commit 50b4606, clean tree) and `summary.txt`.
Development DES with synthetic parameters; **not paper numbers**.

## Question
When does the KV transfer count against the client SLO?
- **T1** first token after transfer: TTFT = prefill + link wait + transfer + one decode step.
- **T2** first token from the prefill node: TTFT ends at prefill; the transfer appears as the gap between tokens 1 and 2 and is diluted in mean TPOT.

## Setup
- Fixed pool: colocated worker C; prefill worker P → stable link → D1; P → long-tail link → D2.
- N0: both links stable. N2: same mean transfer time (10 ms per 1024 tokens); the remote link is 5 ms with probability 0.94 and 88.3 ms with probability 0.06.
- Half the requests have a tight transfer allowance (0.8 × mean), half a loose one (2.5 × mean).
- Joint SLO: TTFT ≤ s_f and mean TPOT ≤ s_d. Five seeds, 4,000 requests each, common random numbers across policies.
- Policies: static (always local), B3 mean, B4 95th percentile of the normalized SLO ratio, RAPD minimum joint violation probability.

## Result (mean of 5 seeds, N2)
| Load | Contract | B3 | B4 | RAPD | RAPD − B3, per seed |
|---|---|---|---|---|---|
| 0.5 | T1 | 0.634 | 0.487 | **0.699** | +0.04 to +0.16 (all positive) |
| 0.5 | T2 | 0.785 | 0.785 | 0.785 | 0 |
| 0.8 | T1 | 0.496 | 0.348 | **0.560** | +0.05 to +0.07 (all positive) |
| 0.8 | T2 | 0.647 | 0.647 | 0.647 | 0 |

- Sanity check: in N0 the three policies make identical choices.
- Under T1, RAPD sends tight-allowance requests to the long-tail link (31–37%) and keeps loose ones on the stable link (7–10% remote). B3 cannot tell the links apart. B4 sees the tail in its 95th percentile and avoids the remote link almost entirely, so it loses the tight requests.
- Under T2 the transfer never touches TTFT and barely moves mean TPOT, so all policies tie on the joint SLO. The tail shows up only as a doubled p99 first-token gap (≈126 ms vs ≈61 ms) and a 1.4–1.9% stall rate (gap > 3 × s_d).

## Implication
RAPD's claim (H1/H2) holds only when the serving stack makes the client wait for the transfer before the first token (T1), or when the SLO includes the first inter-token gap. Calibration (e03) must therefore record client token 1 and token 2 timestamps against the wire-transfer start and end before the main metric is fixed. Under T2 the relevant metric becomes a first-gap / stall SLO.

## Limitations
Synthetic parameters chosen to expose the mechanism; link sharing is FIFO serialization; decode slowdown is fixed at decode start; no B4+/B5 yet; no calibration.

## v6 and colocated-model sensitivity (2026-12-02)
`sweep_baselines.py` (v6, `baselines-v6.json`, commit 6cfc404) adds capacity controls: B0pool (all four GPUs colocated, earliest first token) and B1b (always split, better link). The v5 policies reproduce `baselines-v5.json` exactly.
`sweep_colo_sensitivity.py` (`colo-sensitivity-v1.json`, commit aa88861) varies the colocated decode-slowdown slope C_SLOPE over 0, 0.3, 0.6 (default), 1.2.
- With C_SLOPE ≤ 0.3 the equal-GPU colocated pool meets the SLO for 99.7–100% of requests and beats every split or hybrid policy; with 0.6 and 1.2 the adaptive policies lead. Whether splitting pays is therefore set by an uncalibrated assumption, and the simulator is not used for that question.
- RAPD − B3 keeps its pattern at every slope: gain only with bimodal times (+0.3 to +11.7, most on the slow link); ≤ 0.9 points on identical links and background flows at slopes 0.6 and 1.2; up to 1.4 (identical) and 3.0 (background) at slope 0.3.
