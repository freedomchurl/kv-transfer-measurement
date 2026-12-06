"""Does overlap with other transfers explain per-transfer time spread? (e09 same-host logs)

Run from the repo root:  uv run python studies/s05-risk-aware-pd/analysis/overlap.py
For each cell (model, concurrent clients) prints the coefficient of variation of transfer duration, the
time-averaged number of transfers overlapping each transfer (itself included), their correlation, and the
coefficient of variation after dividing duration by that overlap.
"""
import json
import math
import statistics as st
from pathlib import Path

D = Path("results/s05-risk-aware-pd/e09-model-size/raw/e09")
out = []
for tag in ("Qwen2.5-7B-Instruct", "Qwen2.5-14B-Instruct"):
    X = [json.loads(l) for l in (D / f"{tag}_xfer.jsonl").read_text().splitlines()]
    i = next(j for j, x in enumerate(X) if x.get("marker") == "load") + 1
    seg = [x for x in X[i:] if "dur_s" in x][1:]                      # drop the load warm-up transfer
    ev = [(x["t"] - x["dur_s"], x["t"], x["dur_s"]) for x in seg]
    ov = [sum(max(0.0, min(e, e2) - max(s, s2)) for s2, e2, _ in ev) / d for s, e, d in ev]
    for k, lo in zip((1, 2, 4, 8), (0, 24, 48, 72)):
        d = [x[2] for x in ev[lo:lo + 24]]; o = ov[lo:lo + 24]
        md, mo = st.mean(d), st.mean(o)
        den = math.sqrt(sum((a - md) ** 2 for a in d) * sum((b - mo) ** 2 for b in o)) or 1.0
        row = dict(model=tag, k=k, cv=round(st.pstdev(d) / md, 2), mean_overlap=round(mo, 2),
                   corr=round(sum((a - md) * (b - mo) for a, b in zip(d, o)) / den, 2),
                   cv_normalized=round(st.pstdev([a / b for a, b in zip(d, o)]) / st.mean([a / b for a, b in zip(d, o)]), 2),
                   max_over_min=round(max(d) / min(d), 1))
        out.append(row); print(row)
Path("results/s05-risk-aware-pd/e09-model-size/overlap.json").write_text(json.dumps(out, indent=1))
