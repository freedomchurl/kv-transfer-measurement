"""Summarize an e10-style run (sizes + concurrency with per-transfer log) from its raw files.

Usage (repo root):  uv run python studies/s05-risk-aware-pd/analysis/summarize_samples.py e11-repeat-day e11 [--write]
Prints rows and concurrency cells in the layout of e10 summary.json; with --write, writes <exp>/summary_scripted.json.
Definitions: TTFT medians/percentiles (nearest rank) over the client log; transfer mean and KV size from the decode server's NIXL
histogram delta per size; per-transfer statistics and overlap from <model>_xfer.jsonl after the "load" marker
(the first transfer is the load warm-up), cells of `requests` transfers in the order k = 1, 2, 4, 8.
"""
import json
import math
import statistics as st
import subprocess
import sys
from pathlib import Path

R = Path("results/s05-risk-aware-pd")


def pct(v, q):
    """Nearest-rank percentile v[round(q (n - 1))], the definition used for e09/e10 summary.json and make_tables.py."""
    v = sorted(v)
    return v[round(q * (len(v) - 1))]


def med(v):
    return pct(v, 0.5)


def main(exp, tag, write=False, ks=(1, 2, 4, 8)):
    D = R / exp / "raw" / tag
    T = [json.loads(l) for l in (D / "timing.jsonl").read_text().splitlines()]
    L = [json.loads(l) for l in (D / "load.jsonl").read_text().splitlines()]
    req = [r for r in T if r["kind"] == "request"]
    rows = []
    for nd in (r for r in T if r["kind"] == "nixl_delta"):
        m, w = nd["model"], nd["words"]
        g = lambda lab: [r for r in req if r["label"] == lab and r["model"] == m and r["words"] == w]
        co, pd = [r["ttft"] * 1000 for r in g("colocated")], [r["ttft"] * 1000 for r in g("pd")]
        d = nd["delta"]
        xf = 1000 * d["vllm:nixl_xfer_time_seconds_sum"] / d["vllm:nixl_xfer_time_seconds_count"]
        kv = d["vllm:nixl_bytes_transferred_sum"] / d["vllm:nixl_bytes_transferred_count"] / 1e6
        toks = [r["prompt_tokens"] for r in g("pd")]
        rows.append(dict(model=m.split("/")[-1], words=w, n=len(pd), prompt_tokens_mean=round(st.mean(toks), 1),
                         colocated_ttft_ms=round(med(co)), pd_ttft_ms=round(med(pd)),
                         pd_ttft_p10=round(pct(pd, .1)), pd_ttft_p90=round(pct(pd, .9)), xfer_avg_ms=round(xf),
                         kv_mb=round(kv, 1), throughput_gb_s=round(kv / xf, 2), xfer_share_of_pd_ttft=round(xf / med(pd), 2),
                         other_overhead_ms=round(med(pd) - med(co) - xf)))
    conc = []
    models = sorted({r["model"] for r in rows}, key=lambda m: "14B" in m)
    for m in models:
        X = [json.loads(l) for l in (D / f"{m}_xfer.jsonl").read_text().splitlines()]
        i = next(j for j, x in enumerate(X) if x.get("marker") == "load") + 1
        seg = [x for x in X[i:] if "dur_s" in x][1:]
        ev = [(x["t"] - x["dur_s"], x["t"], x["dur_s"]) for x in seg]
        ov = [sum(max(0.0, min(e, e2) - max(s, s2)) for s2, e2, _ in ev) / d for s, e, d in ev]
        n = len(ev) // len(ks)
        for j, k in enumerate(ks):
            dd = [x[2] * 1000 for x in ev[j * n:(j + 1) * n]]; oo = ov[j * n:(j + 1) * n]
            md, mo = st.mean(dd), st.mean(oo)
            den = math.sqrt(sum((a - md) ** 2 for a in dd) * sum((b - mo) ** 2 for b in oo)) or 1.0
            nrm = [a / b for a, b in zip(dd, oo)]
            pdt = [r["ttft"] * 1000 for r in L if r["kind"] == "request" and r["label"] == f"pd_{m}" and r["k"] == k]
            cot = [r["ttft"] * 1000 for r in L if r["kind"] == "request" and r["label"] == f"colocated_{m}" and r["k"] == k]
            conc.append(dict(model=m, k=k, n=len(dd), xfer_min=round(min(dd)), xfer_p50=round(med(dd)), xfer_p90=round(pct(dd, .9)),
                             xfer_max=round(max(dd)), xfer_avg=round(md), cv=round(st.pstdev(dd) / md, 2),
                             corr_overlap=round(sum((a - md) * (b - mo) for a, b in zip(dd, oo)) / den, 2),
                             cv_normalized=round(st.pstdev(nrm) / st.mean(nrm), 2),
                             ttft_p50=round(med(pdt)), ttft_p90_over_p50=round(pct(pdt, .9) / med(pdt), 2),
                             colo_p90_over_p50=round(pct(cot, .9) / med(cot), 2)))
    for r in rows + conc:
        print(r)
    if write:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        (R / exp / "summary_scripted.json").write_text(json.dumps(dict(
            script="studies/s05-risk-aware-pd/analysis/summarize_samples.py", commit=commit, raw=str(D),
            rows=rows, concurrency=conc), indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--write" in sys.argv)
