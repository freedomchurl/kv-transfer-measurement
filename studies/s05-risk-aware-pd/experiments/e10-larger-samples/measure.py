"""e04: client timing plus exact prompt tokens and decode-side NIXL transfer metrics per prompt size."""
import argparse, json, random, re, time
import httpx

WORDS = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau "
         "upsilon phi chi psi omega").split()


def prompt_of(n_words, seed):
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) for _ in range(n_words))


def one(url, model, prompt, max_tokens):
    body = dict(model=model, prompt=prompt, max_tokens=max_tokens, temperature=0, stream=True,
                ignore_eos=True, stream_options={"include_usage": True})
    t0 = time.perf_counter()
    stamps, usage = [], None
    with httpx.Client(timeout=600) as c:
        with c.stream("POST", url + "/v1/completions", json=body) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith("data: ") or line.strip() == "data: [DONE]":
                    continue
                d = json.loads(line[6:])
                if d.get("usage"):
                    usage = d["usage"]
                ch = d.get("choices") or []
                if ch and ch[0].get("text"):
                    stamps.append(time.perf_counter() - t0)
    return stamps, usage


def scrape(metrics_url):
    """Sum/count of every NIXL histogram or counter on the decode server."""
    if not metrics_url:
        return {}
    out = {}
    for line in httpx.get(metrics_url, timeout=30).text.splitlines():
        if line.startswith("#") or "nixl" not in line.lower() or "_bucket" in line:
            continue
        m = re.match(r"([a-zA-Z_:]+)(\{[^}]*\})?\s+([-+eE0-9.]+)$", line)
        if m and not m.group(1).endswith("_created"):
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--metrics-url", default="")
    ap.add_argument("--words", type=int, nargs="+", default=[500, 2000, 6000])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    one(a.url, a.model, prompt_of(50, 0), 4)  # warm-up
    with open(a.out, "a") as f:
        for w in a.words:
            before = scrape(a.metrics_url)
            for k in range(a.reps):
                s, usage = one(a.url, a.model, prompt_of(w, 1000 * w + k), a.max_tokens)
                rec = dict(kind="request", label=a.label, model=a.model, words=w, rep=k, n_chunks=len(s),
                           prompt_tokens=(usage or {}).get("prompt_tokens"),
                           ttft=s[0] if s else None, gap12=(s[1] - s[0]) if len(s) > 1 else None,
                           mean_later_gap=((s[-1] - s[1]) / (len(s) - 2)) if len(s) > 2 else None)
                f.write(json.dumps(rec) + "\n"); f.flush()
                print(rec, flush=True)
            after = scrape(a.metrics_url)
            if after:
                delta = {k: after[k] - before.get(k, 0.0) for k in after}
                f.write(json.dumps(dict(kind="nixl_delta", label=a.label, model=a.model, words=w, reps=a.reps, delta=delta)) + "\n")
                f.flush()


if __name__ == "__main__":
    main()
