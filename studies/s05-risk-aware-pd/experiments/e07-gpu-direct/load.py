"""e05: closed-loop concurrent load. k workers each send unique prompts of a fixed size; records per-request
client TTFT and the decode server's NIXL histogram deltas (transfer time, bytes) for each (size, k) cell."""
import argparse, asyncio, json, random, re, time
import httpx

WORDS = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau "
         "upsilon phi chi psi omega").split()


def prompt_of(n_words, seed):
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) for _ in range(n_words))


async def one(client, url, model, prompt, max_tokens):
    body = dict(model=model, prompt=prompt, max_tokens=max_tokens, temperature=0, stream=True,
                ignore_eos=True, stream_options={"include_usage": True})
    t0 = time.perf_counter()
    stamps, usage = [], None
    async with client.stream("POST", url + "/v1/completions", json=body) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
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
    if not metrics_url:
        return {}
    out = {}
    for line in httpx.get(metrics_url, timeout=30).text.splitlines():
        if line.startswith("#") or "nixl" not in line.lower():
            continue
        m = re.match(r"([a-zA-Z_:]+)(\{[^}]*\})?\s+([-+eE0-9.]+)$", line)
        if not m or m.group(1).endswith("_created"):
            continue
        key = m.group(1)
        if key.endswith("_bucket"):
            le = re.search(r'le="([^"]+)"', m.group(2) or "")
            key += "|" + (le.group(1) if le else "?")
        out[key] = out.get(key, 0.0) + float(m.group(3))
    return out


async def cell(a, words, k, f):
    before = scrape(a.metrics_url)
    seeds = iter(range(10_000_000 * k + 1000 * words, 10_000_000 * k + 1000 * words + a.requests))
    recs = []
    limits = httpx.Limits(max_connections=64)
    async with httpx.AsyncClient(timeout=900, limits=limits) as client:
        async def worker():
            for seed in seeds:
                s, usage = await one(client, a.url, a.model, prompt_of(words, seed), a.max_tokens)
                recs.append(dict(kind="request", label=a.label, words=words, k=k,
                                 prompt_tokens=(usage or {}).get("prompt_tokens"), ttft=s[0] if s else None,
                                 gap12=(s[1] - s[0]) if len(s) > 1 else None,
                                 mean_later_gap=((s[-1] - s[1]) / (len(s) - 2)) if len(s) > 2 else None))
        t0 = time.perf_counter()
        await asyncio.gather(*[worker() for _ in range(k)])
        wall = time.perf_counter() - t0
    after = scrape(a.metrics_url)
    for r in recs:
        f.write(json.dumps(r) + "\n")
    delta = {key: after[key] - before.get(key, 0.0) for key in after} if after else {}
    f.write(json.dumps(dict(kind="cell", label=a.label, words=words, k=k, n=len(recs), wall_s=wall, nixl=delta)) + "\n")
    f.flush()
    tt = sorted(r["ttft"] for r in recs if r["ttft"])
    xs, xc = delta.get("vllm:nixl_xfer_time_seconds_sum"), delta.get("vllm:nixl_xfer_time_seconds_count")
    print(f"{a.label} words={words} k={k} n={len(recs)} ttft p50={tt[len(tt)//2]*1000:.0f} p90={tt[int(.9*(len(tt)-1))]*1000:.0f} ms"
          + (f" | xfer avg={xs/xc*1000:.0f} ms" if xc else ""), flush=True)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--metrics-url", default="")
    ap.add_argument("--words", type=int, nargs="+", default=[2000, 6000])
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--requests", type=int, default=24)
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    async with httpx.AsyncClient(timeout=900) as c:
        await one(c, a.url, a.model, prompt_of(50, 0), 4)
    with open(a.out, "a") as f:
        for w in a.words:
            for k in a.ks:
                await cell(a, w, k, f)


if __name__ == "__main__":
    asyncio.run(main())
