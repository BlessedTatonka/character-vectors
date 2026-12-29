"""Follow-up measurements with the settings frozen in chosen.json.

python experiments/extra.py poolvec NAME | pool | dims | corpus | bench NAME
"""
import json, os, sys, time
from itertools import combinations
import numpy as np
import pairs as X
from pairs import S, ROOT, ENC, SEEDS
SIX = [c for c in X.TEST["finno"] if c != "rus_Cyrl"]; RU = "rus_Cyrl"
PAIRS = {"finno": list(combinations(SIX, 2)), "finno_rus": [(c, RU) for c in SIX]}


def pools():
    """Unrelated sentences from Wikipedia articles that were not used for the statistics."""
    f = ROOT / "pool.json"
    if f.exists(): return json.loads(f.read_text())
    import pyarrow.parquet as pq
    out = {}
    for c, w in X.TEST["finno"].items():
        used = set(json.loads((ROOT / "inputs/wiki" / f"{w}.selected.json").read_text())); refs = {S.canonical(t) for t in X.flores(c, "devtest")}; want = 100000 if c == RU else 2500; s = set()
        for t in pq.read_table(ROOT / "inputs/wiki" / f"{w}.parquet", columns=["text"])["text"].to_pylist():
            if t.strip() not in used: s.update(p.strip() for p in X.SPLIT.split(t) if 6 <= len(p.split()) <= 60)
            if len(s) > 400000: break
        s = sorted(x for x in s if S.canonical(x) not in refs); out[c] = [s[i] for i in np.random.default_rng(17).permutation(len(s))[:want]]
    f.write_text(json.dumps(out, ensure_ascii=False)); return out


def poolvec(name): S.save(ROOT / "poolvec" / f"{name}.npz", {c: v for c, v in ((c, X.encoder(name, "cuda")(t, 128)) for c, t in pools().items())}, {}); S.log("POOL ENCODED", name)


def setup(seed, articles=None):
    docs = X.documents("finno", seed); docs = {c: d[:articles] for c, d in docs.items()} if articles else docs
    return docs, X.mono_sentences(docs, seed), X.Pair({c: X.gram_bag([d[:600] for d in ds], X.chosen()["buckets"]) for c, ds in docs.items()}, X.projection(X.chosen()["buckets"]))


def ranks(s, truth):
    """Share of queries whose reference is first / among the first ten; ties share the credit for the first place."""
    t = s[np.arange(len(s)), truth][:, None]; above = (s > t).sum(1); return np.array([np.where(above > 0, 0, 1 / (s == t).sum(1)), above < 10], dtype=np.float32)


def pool():
    P_, res, B, kap = pools(), {}, X.chosen()["buckets"], X.chosen()["kappa"]; T = {c: X.flores(c, "devtest") for c in (*SIX, RU)}
    G = {c: X.gram_bag(T[c] + P_[c], B) for c in T}; vec = {e: np.load(ROOT / "vec" / f"{e}.npz") for e in ENC}; far = {e: np.load(ROOT / "poolvec" / f"{e}.npz") for e in ENC}
    full = {e: {c: np.concatenate([vec[e][f"{c}|devtest"], far[e][c]]).astype(np.float32) for c in T} for e in ENC}; mv = {e: {k: vec[e][k] for k in vec[e].files if k.startswith("finno|")} for e in ENC}
    for seed in SEEDS:
        docs, mono, P = setup(seed); M = {c: X.gram_bag(t, B) for c, t in mono.items()}
        for a, b in PAIRS["finno"] + PAIRS["finno_rus"]:
            i, w = P.weights(a, b)
            V = {n: [X.hashed(m, u, P.proj).astype(np.float32) for m in (G[a], G[b], M[a], M[b])] for n, u in (("h", i), ("hw", i * w))}
            for q, r, d in ((a, b, 0), (b, a, 1)) if b != RU else ((a, b, 0),):
                for n in V:
                    x, y, mx, my = V[n] if d == 0 else [V[n][j] for j in (1, 0, 3, 2)]; V_ = (x[:250] @ y.T, (mx @ my.T).std()); res[f"{q}>{r}|{n}|{seed}"] = ranks(V_[0], np.arange(250))
                    for e in ENC:
                        s = full[e][q][:250] @ full[e][r].T; sd = (mv[e][f"finno|{q}|mono{seed}"] @ mv[e][f"finno|{r}|mono{seed}"].T).std(); res[f"{q}>{r}|{e}|{seed}"] = ranks(s, np.arange(250)); res[f"{q}>{r}|{e}+{n}|{seed}"] = ranks(s + kap[n] * sd / V_[1] * V_[0], np.arange(250))
        S.log("pool", seed)
    S.save(ROOT / "items/pool.npz", res, {c: len(t) for c, t in P_.items()}); S.log("POOL DONE")


def curve(kind, values):
    kap, res = X.chosen()["kappa"], {}; B = X.chosen()["buckets"]; T = {c: X.gram_bag(X.flores(c, "devtest"), B) for c in (*SIX, RU)}; vec = {e: np.load(ROOT / "vec" / f"{e}.npz") for e in ENC}
    E = {e: {c: vec[e][f"{c}|devtest"].astype(float) for c in T} for e in ENC}
    for seed in SEEDS:
        if kind == "dims": docs, mono, P = setup(seed)
        for v in values:
            if kind == "corpus": docs, mono, P = setup(seed, v)
            proj = X.projection(B, v) if kind == "dims" and v != "int8" else P.proj; M = {c: X.gram_bag(t, B) for c, t in mono.items()}
            for a, b in PAIRS["finno"] + PAIRS["finno_rus"]:
                i, w = P.weights(a, b)
                for n, u in (("h", i), ("hw", i * w)):
                    x, y, mx, my = [X.hashed(m, u, proj) for m in (T[a], T[b], M[a], M[b])]
                    if v == "int8": x, y = [X.unit(np.clip(np.round(z / np.abs(z).max(1, keepdims=True) * 127), -127, 127)) for z in (x, y)]
                    s, sv = x @ y.T, (mx @ my.T).std(); res[f"{a}-{b}|{v}|{n}|{seed}"] = S.credit(s).astype(np.float32)
                    for e in ENC:  # the scale uses the same 2000 sentences as the main run; the corpus curve changes only the weights and the vector scale
                        sd = (vec[e][f"finno|{a}|mono{seed}"].astype(float) @ vec[e][f"finno|{b}|mono{seed}"].astype(float).T).std(); res[f"{a}-{b}|{v}|{e}+{n}|{seed}"] = S.credit(E[e][a] @ E[e][b].T + kap[n] * sd / sv * s).astype(np.float32)
        S.log(kind, seed)
    S.save(ROOT / "items" / f"{kind}.npz", res, {"values": [str(v) for v in values]}); S.log(kind.upper(), "DONE")


def bench(name):
    import torch
    n = int(os.environ["OMP_NUM_THREADS"]); torch.set_num_threads(n); texts = [t for c in ("udm", "myv") for t in X.flores(c, "devtest")[:100]]; out = {"threads": n, "cpu": next(l.split(":")[1].strip() for l in open("/proc/cpuinfo") if "model name" in l), "load": os.getloadavg()[0]}
    def timed(f, rounds):
        for t in texts[:20]: f(t)
        r = []
        for _ in range(rounds):
            for t in texts: a = time.perf_counter(); f(t); r.append(1000 * (time.perf_counter() - a))
        return dict(median_ms=float(np.median(r)), p95_ms=float(np.percentile(r, 95)))
    if name == "vector":
        a = time.perf_counter(); docs = X.documents("finno", 17); docs = {c: docs[c] for c in ("udm", "myv")}; b = time.perf_counter(); X._crc.clear(); B = X.chosen()["buckets"]
        P = X.Pair({c: X.gram_bag([d[:600] for d in ds], B) for c, ds in docs.items()}, X.projection(B)); i, w = P.weights("udm", "myv"); u = (i * w).astype(np.float16).astype(np.float32); out["statistics_two_languages_s"] = time.perf_counter() - b; out["weights_KiB_float16"] = B * 2 / 1024
        f = lambda t: X.hashed(X.gram_bag([t], B), u, P.proj)
        import zlib
        C, Sg = tables(B)
        def g(t):
            h = np.fromiter((zlib.crc32(q.encode()) % B for w_ in S.canonical(t).split() for q in grams(" " + w_ + " ")), dtype=np.int64); v = np.bincount(C[h].ravel(), (Sg[h] * u[h, None]).ravel(), X.D); return v / np.linalg.norm(v)
        assert np.allclose(g(texts[0]), f(texts[0])[0], atol=1e-6); out |= timed(g, 5)
    else:
        go = X.encoder(name, "cpu"); out |= timed(lambda t: go([t]), 1)
        from transformers import AutoModel
        hf = (X.OLD if name in ("LaBSE", "e5-small") else ROOT) / "hf"; net = AutoModel.from_pretrained(ENC[name][0], cache_dir=hf); out["parameters_M"] = sum(p.numel() for p in net.parameters()) / 1e6; out["MiB_float32"] = out["parameters_M"] * 4e6 / 2**20
    p = ROOT / "bench" / f"{name}-{n}.json"; p.parent.mkdir(exist_ok=True); p.write_text(json.dumps(out, indent=1)); print(name, out)


def grams(w):
    return [w[i:i + n] for n in (3, 4, 5) for i in range(max(1, len(w) - n + 1))]


def tables(B):
    """Coordinates and signs of every bucket, the same hash as in projection()."""
    seeds = np.arange(1, B + 1, dtype=np.uint64); c, s = [], []
    for k in range(X.HITS):
        h = (seeds + np.uint64((k + 1) * 0x9E3779B97F4A7C15 % 2**64)) * np.uint64(0xBF58476D1CE4E5B9); h ^= h >> np.uint64(31); h *= np.uint64(0x94D049BB133111EB); h ^= h >> np.uint64(29)
        c.append((h % np.uint64(X.D)).astype(np.int64)); s.append(1.0 - 2.0 * ((h >> np.uint64(40)) & np.uint64(1)).astype(float))
    return np.stack(c, 1), np.stack(s, 1)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"poolvec": lambda: poolvec(a[1]), "pool": pool, "dims": lambda: curve("dims", [64, 128, 256, 512, 1024, 2048, 4096, "int8"]), "corpus": lambda: curve("corpus", [30, 100, 300, 1000, 3000]), "bench": lambda: bench(a[1])}[a[0]]()
