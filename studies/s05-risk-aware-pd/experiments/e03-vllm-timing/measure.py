"""e03: where does the KV transfer show up for the client — TTFT (T1) or the token-1→token-2 gap (T2)?

Streams /v1/completions and records client-side timestamps of the first and second token.
Run on the pod against an endpoint; writes one JSON line per request.
"""
import argparse, json, time, random
import httpx

WORDS = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau "
         "upsilon phi chi psi omega").split()


def prompt_of(n_words, seed):
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) for _ in range(n_words))


def one(url, model, prompt, max_tokens):
    body = dict(model=model, prompt=prompt, max_tokens=max_tokens, temperature=0, stream=True,
                ignore_eos=True)
    t0 = time.perf_counter()
    stamps = []
    with httpx.Client(timeout=300) as c:
        with c.stream("POST", url + "/v1/completions", json=body) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith("data: ") or line.strip() == "data: [DONE]":
                    continue
                d = json.loads(line[6:])
                txt = d["choices"][0].get("text", "")
                if txt:
                    stamps.append(time.perf_counter() - t0)
    return stamps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--words", type=int, nargs="+", default=[200, 1500, 6000])
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    one(a.url, a.model, prompt_of(50, 0), 4)  # warm-up
    with open(a.out, "a") as f:
        for w in a.words:
            for k in range(a.reps):
                s = one(a.url, a.model, prompt_of(w, 1000 * w + k), a.max_tokens)  # unique prompt: no prefix-cache hit
                rec = dict(label=a.label, words=w, rep=k, n_chunks=len(s),
                           ttft=s[0] if s else None, tok2=s[1] if len(s) > 1 else None,
                           gap12=(s[1] - s[0]) if len(s) > 1 else None,
                           mean_later_gap=((s[-1] - s[1]) / (len(s) - 2)) if len(s) > 2 else None)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(rec, flush=True)


if __name__ == "__main__":
    main()
