"""Generate the paper's LaTeX tables from results files (no hand-copied numbers).

Run: uv run python studies/s05-risk-aware-pd/analysis/make_tables.py
Writes results/s05-risk-aware-pd/tables/*.tex and manifest.json.
"""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
R = ROOT / "results" / "s05-risk-aware-pd"
OUT = R / "tables"
OUT.mkdir(exist_ok=True)
SRC = {}


def load(rel):
    SRC[rel] = True
    return json.loads((R / rel).read_text())


def num(x, nd=0):
    s = f"{x:,.{nd}f}"
    return s.replace(",", "{,}")


def short(model):
    return model.replace("Qwen2.5-", "").replace("-Instruct", "")


def write(name, lines):
    (OUT / name).write_text("\n".join(lines) + "\n")
    print("ok", name)


def mean_tokens(raw_rel):
    """Mean prompt tokens of the P/D requests per (model, words), read from the raw client log.
    summary.json "prompt_tokens" is the first request's count only; kv_mb is the mean over the same P/D requests
    (NIXL bytes_transferred_sum / count, warm-up excluded), so KB per token = kv_mb / mean tokens."""
    SRC[raw_rel] = True
    acc = {}
    for line in (R / raw_rel).read_text().splitlines():
        r = json.loads(line)
        if r.get("kind") == "request" and r.get("label") == "pd" and r.get("prompt_tokens"):
            acc.setdefault((short(r["model"].split("/")[-1]), r["words"]), []).append(r["prompt_tokens"])
    return {k: sum(v) / len(v) for k, v in acc.items()}


def tab_share_all():
    runs = [("M1", "e04-transfer-share", 10, "summary.json"), ("M4", "e09-model-size", 10, "summary.json"),
            ("M5", "e10-larger-samples", 30, "summary.json"), ("M6", "e11-repeat-day", 30, "summary_scripted.json")]
    out = []
    for mach, exp, n, sname in runs:
        tok = mean_tokens(f"{exp}/raw/{exp[:3]}/timing.jsonl")
        for r in load(f"{exp}/{sname}")["rows"]:
            t = tok[(short(r["model"]), r["words"])]
            kb = r["kv_mb"] * 1000 / t
            out.append((["1.5B", "7B", "14B"].index(short(r["model"])), mach, r["words"],
                        f"{short(r['model'])} & {mach} & {n} & {num(t)} & {num(r['colocated_ttft_ms'])} & {num(r['pd_ttft_ms'])} & "
                        f"{num(r['kv_mb'], 1)} & {num(kb, 1)} & {num(r['xfer_avg_ms'])} & {r['throughput_gb_s']:.2f} & "
                        f"{round(r['xfer_share_of_pd_ttft'] * 100)}\\% & {num(r['other_overhead_ms'])} \\\\"))
    out.sort(key=lambda t: t[:3])
    lines, prev = [], None
    for key in out:
        if prev is not None and key[0] != prev:
            lines.append("\\midrule")
        prev = key[0]
        lines.append(key[3])
    write("share_all.tex", lines)


def tab_concurrency_machines():
    rows = {}
    for r in load("e05-concurrency-fastpath/summary.json")["rows"]:
        if r["label"] == "default" and r["words"] == 2000:
            rows[("M2", r["k"])] = (r["n"], r["xfer_avg_ms"], r["ttft_p50"], r["ttft_p90"] / r["ttft_p50"], r["colo_ttft_p50"], r["colo_ttft_p90"] / r["colo_ttft_p50"])
    for r in load("e09-model-size/summary.json")["concurrency"]:
        if "7B" in r["model"]:
            rows[("M4", r["k"])] = (r["n"], r["xfer_avg"], r["ttft_p50"], r["ttft_p90_over_p50"], r["colo_ttft_p50"], r["colo_p90_over_p50"])
    d10 = load("e10-larger-samples/summary.json")
    raw = [json.loads(l) for l in (R / "e10-larger-samples/raw/e10/load.jsonl").read_text().splitlines()]
    SRC["e10-larger-samples/raw/e10/load.jsonl"] = True
    for r in d10["concurrency"]:
        if "7B" in r["model"]:
            co = sorted(x["ttft"] * 1000 for x in raw if x["kind"] == "request" and x["label"] == "colocated_Qwen2.5-7B-Instruct" and x["k"] == r["k"])
            rows[("M5", r["k"])] = (r["n"], r["xfer_avg"], r["ttft_p50"], r["ttft_p90_over_p50"], co[round(0.5 * (len(co) - 1))], r["colo_p90_over_p50"])
    for r in load("e11-repeat-day/summary_scripted.json")["concurrency"]:
        if "7B" in r["model"]:
            raw11 = [json.loads(l) for l in (R / "e11-repeat-day/raw/e11/load.jsonl").read_text().splitlines()]
            SRC["e11-repeat-day/raw/e11/load.jsonl"] = True
            co = sorted(x["ttft"] * 1000 for x in raw11 if x["kind"] == "request" and x["label"] == "colocated_Qwen2.5-7B-Instruct" and x["k"] == r["k"])
            rows[("M6", r["k"])] = (r["n"], r["xfer_avg"], r["ttft_p50"], r["ttft_p90_over_p50"], co[round(0.5 * (len(co) - 1))], r["colo_p90_over_p50"])
    lines = []
    for m in ("M2", "M4", "M5", "M6"):
        if lines:
            lines.append("\\midrule")
        for k in (1, 2, 4, 8):
            n, xf, t50, tr, c50, cr = rows[(m, k)]
            lines.append(f"{m} & {n} & {k} & {num(xf)} & {num(t50)} & {tr:.2f} & {num(c50)} & {cr:.2f} \\\\")
    write("concurrency_machines.tex", lines)


def tab_per_transfer():
    ov = {(r["model"], r["k"]): r for r in load("e09-model-size/overlap.json")}
    lines = []
    for mach, rel in (("M4", "e09-model-size/summary.json"), ("M5", "e10-larger-samples/summary.json"), ("M6", "e11-repeat-day/summary_scripted.json")):
        for model in ("Qwen2.5-7B-Instruct", "Qwen2.5-14B-Instruct"):
            if lines:
                lines.append("\\midrule")
            for r in load(rel)["concurrency"]:
                if r["model"] != model:
                    continue
                o = ov[(model, r["k"])] if mach == "M4" else dict(cv=r["cv"], corr=r["corr_overlap"], cv_normalized=r["cv_normalized"])
                corr = "--" if r["k"] == 1 else f"{o['corr']:.2f}".replace("-", "$-$")
                lines.append(f"{short(model)} & {mach} & {r['k']} & {r['n']} & {num(r['xfer_min'])} & {num(r['xfer_p50'])} & {num(r['xfer_p90'])} & {num(r['xfer_max'])} & "
                             f"{o['cv']:.2f} & {corr} & {o['cv_normalized']:.2f} \\\\")
    write("per_transfer.tex", lines)


def tab_transport():
    names = {"default": "Defaults (host buffers)", "cuda": "GPU buffers", "cudaucx": "GPU buffers, GPU transports requested"}
    d = load("e05-concurrency-fastpath/summary.json")
    lines = []
    for lab in ("default", "cuda", "cudaucx"):
        rs = {r["k"]: r for r in d["rows"] if r["label"] == lab and r["words"] == 2000}
        lines.append(f"{names[lab]} & TCP & {rs[1]['per_transfer_gb_s']:.2f} & " + " & ".join(num(rs[k]["xfer_avg_ms"]) for k in (1, 2, 4, 8)) + " \\\\")
    write("transport.tex", lines)


def tab_wan():
    lines, prev = [], None
    for r in load("e08-two-node-wan/summary.json")["rows"]:
        if prev is not None and r["words"] != prev:
            lines.append("\\midrule")
        prev = r["words"]
        lines.append(f"{num(r['kv_mb'], 1)} & {r['k']} & {r['xfer_min'] / 1000:.2f} & {r['xfer_p50'] / 1000:.2f} & {r['xfer_p90'] / 1000:.2f} & {r['xfer_max'] / 1000:.2f} & "
                     f"{r['p90_over_p50']:.2f} & {r['mbit_s_per_transfer']:.1f} & {r['ttft_p50'] / 1000:.2f} & {num(r['colo_ttft_p50'])} & {r['xfer_share'] * 100:.1f}\\% \\\\")
    write("wan.tex", lines)


def pts(d):
    f = lambda v: f"{v * 100:+.1f}".replace("-", "$-$")
    return f"{f(d['mean'])} [{f(d['lo'])}, {f(d['hi'])}]"


def tab_sim():
    d = load("e02-des/links-v3.json")
    speeds = {0.4: "0.4\\,GB/s", 1.25: "10\\,GbE", 5.0: "40\\,Gb/s", 12.5: "100\\,Gb/s", 50.0: "400\\,Gb/s"}
    reg = [("N0", 1.0, "Identical links (control)"), ("N2", 1.0, "Bimodal, equal mean"), ("N3", 1.0, "Good/bad states, equal mean"), ("N5", 1.0, "Background flows (mean 1)"), ("N5", 4.0, "Background flows (mean 4)"), ("N5", 16.0, "Background flows (mean 16)")]
    S = {(s["speed"], s["regime"], s["bg"], s["load"]): s for s in d["summary"]}
    lines = []
    for sp, spn in speeds.items():
        if lines:
            lines.append("\\midrule")
        for rg, bg, name in reg:
            a, b = S[(sp, rg, bg, 0.6)], S[(sp, rg, bg, 0.9)]
            lines.append(f"{spn} & {name} & {a['mean']['B3'] * 100:.1f} & {a['mean']['RAPD'] * 100:.1f} & {pts(a['rapd_minus_B3'])} & "
                         f"{b['mean']['B3'] * 100:.1f} & {b['mean']['RAPD'] * 100:.1f} & {pts(b['rapd_minus_B3'])} \\\\")
    write("sim_links.tex", lines)
    d = load("e02-des/measured-v4.json")
    S = {(s["speed"], s["regime"], s["load"]): s for s in d["summary"]}
    names = {"N0": "No residuals (control)", "M0": "Residuals on one link", "M1": "Residuals on both links"}
    lines = []
    for sp in (0.4, 1.25):
        if lines:
            lines.append("\\midrule")
        for rg in ("N0", "M0", "M1"):
            a, b = S[(sp, rg, 0.6)], S[(sp, rg, 0.9)]
            lines.append(f"{speeds[sp]} & {names[rg]} & {a['mean']['B3'] * 100:.1f} & {a['mean']['RAPD'] * 100:.1f} & {pts(a['rapd_minus_B3'])} & "
                         f"{b['mean']['B3'] * 100:.1f} & {b['mean']['RAPD'] * 100:.1f} & {pts(b['rapd_minus_B3'])} \\\\")
    write("sim_measured.tex", lines)


def tab_ladder():
    d = load("e02-des/baselines-v6.json")
    speeds = {0.4: "0.4\\,GB/s", 1.25: "10\\,GbE", 12.5: "100\\,Gb/s"}
    names = {"N0": "Identical", "N2": "Bimodal", "N5": "Background"}
    lines = []
    for load_ in (0.6, 0.9):
        if lines:
            lines.append("\\midrule")
        for s in d["summary"]:
            if s["load"] != load_:
                continue
            a = s["attainment"]
            lines.append(f"{load_} & {speeds[s['speed']]} & {names[s['regime']]} & " + " & ".join(f"{a[p] * 100:.1f}" for p in ("B0pool", "B1", "B1b", "B2", "B3", "B4", "RAPD", "oracle")) + " \\\\")
    write("ladder.tex", lines)


def tab_calc():
    """Calculated, not measured: transfer share of P/D TTFT at nominal link rates, n transfers sharing a link equally."""
    rows = {(short(r["model"]), r["words"]): r for r in load("e10-larger-samples/summary.json")["rows"]}
    tok = mean_tokens("e10-larger-samples/raw/e10/timing.jsonl")
    lines = []
    for key in (("7B", 2000), ("7B", 6000), ("14B", 2000), ("14B", 6000)):
        r = rows[key]
        for n in (1, 8):
            cells = []
            for gbs in (1.25, 5.0, 12.5, 50.0):
                x = r["kv_mb"] / 1000 / gbs * 1000 * n
                cells.append(f"{100 * x / (r['colocated_ttft_ms'] + r['other_overhead_ms'] + x):.1f}\\%")
            lines.append(f"{key[0]} & {num(tok[key])} & {num(r['kv_mb'])} & {n} & " + " & ".join(cells) + " \\\\")
    write("calc.tex", lines)


def rng(v, nd=1, sign=False):
    lo, hi = min(v), max(v)
    f = (lambda x: f"{round(x, nd) + 0.0:+.{nd}f}".replace("-", "$-$")) if sign else (lambda x: f"{x:.{nd}f}")
    return f(lo) if abs(hi - lo) < 0.05 else f"{f(lo)} to {f(hi)}" if sign else f"{f(lo)}--{f(hi)}"


def tab_colo_sens():
    """Simulation: sensitivity to the colocated decode-slowdown slope (ranges over the three link speeds)."""
    d = load("e02-des/colo-sensitivity-v1.json")
    lines = []
    for slope in d["slopes"]:
        for load_ in (0.6, 0.9):
            S = [s for s in d["summary"] if s["c_slope"] == slope and s["load"] == load_]
            a = lambda p, regs=("N0", "N2", "N5"): [100 * s["attainment"][p] for s in S if s["regime"] in regs]
            best = [100 * max(s["attainment"]["B3"], s["attainment"]["RAPD"]) for s in S]
            diff = lambda regs: [100 * s["rapd_minus_b3"] for s in S if s["regime"] in regs]
            tag = " (default)" if slope == d["default_slope"] else ""
            lines.append(f"{slope}{tag} & {load_} & {rng(a('B0pool'))} & {rng(a('B1b'))} & {rng(best)} & "
                         f"{rng(diff(('N0', 'N5')), sign=True)} & {rng(diff(('N2',)), sign=True)} \\\\")
        if slope != d["slopes"][-1]:
            lines.append("\\midrule")
    write("colo_sens.tex", lines)


if __name__ == "__main__":
    for f in (tab_share_all, tab_concurrency_machines, tab_per_transfer, tab_transport, tab_wan, tab_sim, tab_ladder, tab_calc, tab_colo_sens):
        f()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    (OUT / "manifest.json").write_text(json.dumps({"generated_by": "studies/s05-risk-aware-pd/analysis/make_tables.py", "commit_at_generation": commit, "sources": sorted(SRC)}, indent=1) + "\n")
