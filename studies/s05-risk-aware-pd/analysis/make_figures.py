"""Figures for the kv-transfer paper, generated only from committed results files.

Run from the repo root:  uv run python studies/s05-risk-aware-pd/analysis/make_figures.py
Writes PDFs and a manifest (source files, commit) to results/s05-risk-aware-pd/figures/.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path("results/s05-risk-aware-pd")
OUT = R / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 7, "legend.fontsize": 6, "legend.title_fontsize": 6, "lines.linewidth": 1.0, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
                     "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False, "pdf.fonttype": 42})
C = {"1.5B": "#4c78a8", "7B": "#f58518", "14B": "#54a24b", "pd": "#f58518", "colo": "#4c78a8", "gray": "#777777"}
used = {}


def load(path):
    used[str(path)] = True
    return json.loads(Path(path).read_text())


def jsonl(path):
    used[str(path)] = True
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def tag(model):
    return next(t for t in ("1.5B", "14B", "7B") if t in model)


def fig_timeline():
    r = next(x for x in load(R / "e04-transfer-share/summary.json")["rows"] if "7B" in x["model"] and x["words"] == 2000)
    pre, xf, ovh = r["colocated_ttft_ms"], r["xfer_avg_ms"], r["other_overhead_ms"]
    fig, ax = plt.subplots(figsize=(3.5, 1.15))
    ax.grid(False)
    for y, segs in ((1, [(0, pre, "#9ecae9", "prefill")]),
                    (0, [(0, pre, "#9ecae9", "prefill"), (pre, ovh, "#d9d9d9", "other"), (pre + ovh, xf, "#ffbf79", "KV transfer")])):
        for x0, w, col, lab in segs:
            ax.barh(y, w, left=x0, color=col, edgecolor="white", height=0.55)
            ax.text(x0 + w / 2, y, lab, ha="center", va="center", fontsize=6)
    ax.plot([pre, pre], [0.7, 1.3], color="black", lw=0.8); ax.text(pre + 8, 1.36, "first token", fontsize=6, va="bottom")
    end = pre + ovh + xf
    ax.plot([end, end], [-0.3, 0.3], color="black", lw=0.8); ax.text(end - 8, -0.36, "first token", fontsize=6, va="top", ha="right")
    ax.set(yticks=[0, 1], yticklabels=["P/D", "Colocated"], xlabel="Time since request arrival (ms)", ylim=(-0.75, 1.75), xlim=(0, end * 1.04))
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    fig.tight_layout(); fig.savefig(OUT / "timeline.pdf"); plt.close(fig)


def mean_tokens(path):
    """Mean prompt tokens of the P/D requests per (model tag, words); summary.json "prompt_tokens" is one request's."""
    acc = {}
    for r in jsonl(path):
        if r.get("kind") == "request" and r.get("label") == "pd" and r.get("prompt_tokens"):
            acc.setdefault((tag(r["model"]), r["words"]), []).append(r["prompt_tokens"])
    return {k: sum(v) / len(v) for k, v in acc.items()}


def fig_share():
    t4 = mean_tokens(R / "e04-transfer-share/raw/e04/timing.jsonl")
    rows = [dict(r, prompt_tokens=t4[(tag(r["model"]), r["words"])]) for r in load(R / "e04-transfer-share/summary.json")["rows"]]
    p9 = R / "e09-model-size/summary.json"
    if p9.exists():
        t9 = mean_tokens(R / "e09-model-size/raw/e09/timing.jsonl")
        rows += [dict(r, prompt_tokens=t9[(tag(r["model"]), r["words"])]) for r in load(p9)["rows"] if "14B" in r["model"]]
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.7))
    for m in sorted({tag(r["model"]) for r in rows}, key=lambda t: float(t[:-1])):
        rs = sorted((r for r in rows if tag(r["model"]) == m), key=lambda r: r["prompt_tokens"])
        x = [r["prompt_tokens"] for r in rs]
        ax[0].plot(x, [r["kv_mb"] for r in rs], "o-", color=C[m], label=m, ms=3)
        ax[1].plot(x, [100 * r["xfer_share_of_pd_ttft"] for r in rs], "o-", color=C[m], label=m, ms=3)
    ax[0].set(xlabel="Prompt tokens", ylabel="KV transferred (MB)")
    ax[1].set(xlabel="Prompt tokens", ylabel="Transfer share of P/D TTFT (%)", ylim=(0, 70))
    ax[0].legend(title="Model")
    fig.tight_layout(); fig.savefig(OUT / "share_vs_tokens.pdf"); plt.close(fig)


def fig_concurrency():
    rows = [r for r in load(R / "e05-concurrency-fastpath/summary.json")["rows"] if r["label"] == "default" and r["words"] == 2000]
    rows.sort(key=lambda r: r["k"])
    k = [r["k"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.7))
    ax[0].plot(k, [r["xfer_avg_ms"] for r in rows], "o-", color=C["pd"], ms=3)
    ax[0].plot(k, [rows[0]["xfer_avg_ms"] * x for x in k], ":", color=C["gray"], label="linear in clients")
    ax[0].set(xlabel="Concurrent clients", ylabel="Mean transfer time (ms)", xticks=k); ax[0].legend()
    ax[1].plot(k, [r["ttft_p90"] / r["ttft_p50"] for r in rows], "o-", color=C["pd"], ms=3, label="P/D")
    ax[1].plot(k, [r["colo_ttft_p90"] / r["colo_ttft_p50"] for r in rows], "s--", color=C["colo"], ms=3, label="Colocated")
    ax[1].set(xlabel="Concurrent clients", ylabel="TTFT p90 / p50", xticks=k); ax[1].legend()
    fig.tight_layout(); fig.savefig(OUT / "concurrency_same_host.pdf"); plt.close(fig)


def fig_wan():
    load_rows = jsonl(R / "e08-two-node-wan/raw/podA/e08/load.jsonl")
    xf = jsonl(R / "e08-two-node-wan/raw/podB/e08/wan_xfer.jsonl")
    cells = [r for r in load_rows if r["kind"] == "cell" and r["label"] == "pd_wan"]
    i = len(xf) - sum(c["n"] for c in cells)
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.7))
    rng = np.random.default_rng(0)
    pos, lab = 0, []
    for c in cells:
        seg = [x["dur_s"] for x in xf[i:i + c["n"]]]; i += c["n"]
        if c["words"] != 2000:
            continue
        ax[0].scatter(pos + rng.uniform(-0.12, 0.12, len(seg)), seg, s=8, color=C["pd"], alpha=0.8, lw=0)
        ax[0].hlines(np.median(seg), pos - 0.25, pos + 0.25, color="black", lw=1)
        lab.append(str(c["k"])); pos += 1
    ax[0].set(xticks=range(len(lab)), xticklabels=lab, xlabel="Concurrent clients", ylabel="Transfer time (s)", ylim=(0, None))
    s = load(R / "e08-two-node-wan/summary.json")["rows"]
    for w, m in ((200, "o"), (500, "s"), (2000, "^")):
        rs = sorted((r for r in s if r["words"] == w), key=lambda r: r["k"])
        ax[1].plot([r["k"] for r in rs], [r["mbit_s_per_transfer"] for r in rs], m + "-", ms=3, label=f"{rs[0]['kv_mb']:.0f} MB")
    ax[1].set(xlabel="Concurrent clients", ylabel="Rate per transfer (Mbit/s)", xticks=[1, 2, 4], ylim=(0, None)); ax[1].legend(title="KV size")
    fig.tight_layout(); fig.savefig(OUT / "wan_per_transfer.pdf"); plt.close(fig)


def fig_same_host_per_transfer():
    D = R / "e09-model-size/raw/e09"
    L = jsonl(D / "load.jsonl")
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.7), sharey=False)
    rng = np.random.default_rng(0)
    for a, tagname in zip(ax, ("Qwen2.5-7B-Instruct", "Qwen2.5-14B-Instruct")):
        X = jsonl(D / f"{tagname}_xfer.jsonl")
        i = next(j for j, x in enumerate(X) if x.get("marker") == "load") + 1
        seg = [x["dur_s"] for x in X[i:] if "dur_s" in x]
        cells = [r for r in L if r["kind"] == "cell" and r["label"] == f"pd_{tagname}"]
        j = len(seg) - sum(c["n"] for c in cells)
        for pos, c in enumerate(cells):
            d = seg[j:j + c["n"]]; j += c["n"]
            a.scatter(pos + rng.uniform(-0.15, 0.15, len(d)), d, s=4, color=C[tag(tagname)], alpha=0.8, lw=0)
            a.hlines(np.median(d), pos - 0.3, pos + 0.3, color="black", lw=0.8)
        a.set(xticks=range(len(cells)), xticklabels=[str(c["k"]) for c in cells], xlabel="Concurrent clients", title=tag(tagname), ylim=(0, None))
        a.title.set_fontsize(8)
    ax[0].set_ylabel("Transfer time (s)")
    fig.tight_layout(); fig.savefig(OUT / "same_host_per_transfer.pdf"); plt.close(fig)


def fig_calculated():
    r = next(x for x in load(R / "e04-transfer-share/summary.json")["rows"] if "7B" in x["model"] and x["words"] == 6000)
    prefill, kv_gb = r["colocated_ttft_ms"], r["kv_mb"] / 1000
    ovh = r["other_overhead_ms"]
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    n = np.array([1, 2, 4, 8, 16, 32, 64])
    for name, bw in (("0.4 GB/s (measured)", 0.4), ("10 GbE", 1.25), ("100 Gb", 12.5), ("400 Gb", 50.0)):
        x = kv_gb / bw * 1000 * n
        ax.plot(n, 100 * x / (prefill + ovh + x), "o-", ms=2.5, label=name)
    ax.set(xscale="log", xticks=n, xticklabels=[str(v) for v in n], xlabel="Transfers sharing the link", ylabel="Transfer share of TTFT (%)", ylim=(0, 100))
    ax.legend(title="Link (calculated)", fontsize=6.5, title_fontsize=6.5)
    fig.tight_layout(); fig.savefig(OUT / "calculated_share.pdf"); plt.close(fig)


def fig_sim():
    S = load(R / "e02-des/links-v3.json")["summary"]
    speeds = [0.4, 1.25, 5.0, 12.5, 50.0]
    cases = [("N0", 1.0, "identical"), ("N2", 1.0, "long tail"), ("N3", 1.0, "good/bad"), ("N5", 1.0, "shared, 1 flow"), ("N5", 4.0, "shared, 4"), ("N5", 16.0, "shared, 16")]
    M = np.array([[100 * next(s for s in S if (s["speed"], s["regime"], s["bg"], s["load"]) == (sp, rg, bg, 0.6))["rapd_minus_B3"]["mean"]
                   for rg, bg, _ in cases] for sp in speeds])
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    im = ax.imshow(M, cmap="RdBu", vmin=-10, vmax=10, aspect="auto")
    ax.grid(False)
    ax.set(xticks=range(len(cases)), yticks=range(len(speeds)), yticklabels=["0.4", "1.25", "5", "12.5", "50"], ylabel="Link speed (GB/s)")
    ax.set_xticklabels([c[2] for c in cases], rotation=30, ha="right")
    for (a, b), v in np.ndenumerate(M):
        ax.text(b, a, f"{v:+.1f}", ha="center", va="center", fontsize=6.5, color="white" if abs(v) > 6 else "black")
    fig.colorbar(im, ax=ax, label="Attainment gain (points)")
    fig.tight_layout(); fig.savefig(OUT / "sim_policy_gain.pdf"); plt.close(fig)


if __name__ == "__main__":
    # tree state before this script writes its own (tracked) outputs
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip())
    for f in (fig_timeline, fig_share, fig_concurrency, fig_same_host_per_transfer, fig_wan, fig_calculated, fig_sim):
        f(); print("ok", f.__name__)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (OUT / "manifest.json").write_text(json.dumps(dict(commit=commit, dirty=dirty, sources=sorted(used)), indent=1))
