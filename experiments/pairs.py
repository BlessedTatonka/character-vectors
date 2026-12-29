"""Hashed n-gram vector with pair weights as an addition to multilingual encoders. Plan: plan.json.

python experiments/pairs.py fetch | encode NAME | dev GROUP | choose | run GROUP
"""
import argparse, json, re, zlib
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix, diags
HERE = Path(__file__).resolve().parent
import common as S

PLAN = json.loads((HERE / "plan.json").read_text())
ROOT = OLD = HERE.parent / "results"
DEV, TEST = PLAN["groups"]["dev"], PLAN["groups"]["test"]
GROUPS = {**DEV, **TEST}
BAD, SEEDS, ENC = set(PLAN["unsupported_by_labse"]), PLAN["fixed"]["seeds"], PLAN["encoders"]
KAPPA, RANKS, BUCKETS = PLAN["choices_on_dev"]["kappa"], PLAN["choices_on_dev"]["lir_rank"], PLAN["choices_on_dev"]["buckets"]
D, HITS, MONO, BIG = PLAN["fixed"]["D"], PLAN["fixed"]["hits"], 2000, 262144
SPLIT = re.compile(r"[\r\n]+|(?<=[.!?…।])\s+")


# ------------------------------------------------------------ vectors
_crc = {}
def gram_bag(texts, buckets=BIG):
    rows = []
    for t in texts:
        row = []
        for w in S.canonical(t).split():
            w = " " + w + " "
            for n in (3, 4, 5):
                for i in range(max(1, len(w) - n + 1)):
                    g = w[i:i + n]; h = _crc.get(g)
                    if h is None: h = _crc[g] = zlib.crc32(g.encode())
                    row.append(h % buckets)
        rows.append(np.array(row, dtype=np.int64))
    return S.bag(rows, buckets)


def projection(buckets, dim=D):
    seeds, cols, signs = np.arange(1, buckets + 1, dtype=np.uint64), [], []
    for k in range(HITS):
        h = (seeds + np.uint64((k + 1) * 0x9E3779B97F4A7C15 % 2**64)) * np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(31); h *= np.uint64(0x94D049BB133111EB); h ^= h >> np.uint64(29)
        cols.append((h % np.uint64(dim)).astype(np.int64)); signs.append(1.0 - 2.0 * ((h >> np.uint64(40)) & np.uint64(1)).astype(float))
    return csr_matrix((np.concatenate(signs), (np.tile(np.arange(buckets), HITS), np.concatenate(cols))), shape=(buckets, dim))


def unit(v):
    n = np.linalg.norm(v, axis=1, keepdims=True); return v / np.where(n > 0, n, 1)


def hashed(m, weight, proj): return unit(np.asarray((m @ diags(weight) @ proj).todense()))
def sparse_unit(m, weight):
    m = (m @ diags(weight)).tocsr(); n = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel()); return diags(1 / np.where(n > 0, n, 1)) @ m
def dot(a, b):
    s = a @ b.T; return np.asarray(s.todense()) if hasattr(s, "todense") else s


# language removal: every function gets {language: unlabelled unit vectors} and returns {language: function}
def centre(mono): return {c: (lambda v, m=m.mean(axis=0): unit(v - m)) for c, m in mono.items()}
def lir(mono, r):
    out = {}
    for c, m in mono.items():
        _, vec = np.linalg.eigh(m.T @ m); b = vec[:, -r:]; out[c] = lambda v, b=b: unit(v - (v @ b) @ b.T)
    return out
def lsar(mono):
    M = np.array([m.mean(axis=0) for m in mono.values()]); M = M - M.mean(axis=0); b = np.linalg.svd(M, full_matrices=False)[2][:len(mono) - 1].T
    return {c: (lambda v: unit(v - (v @ b) @ b.T)) for c in mono}


# ------------------------------------------------------------ data
def fetch(): S.fetch(ROOT, GROUPS)


def bible():
    import samples; return samples.panels(ROOT)


def flores(c, s):
    t = S.flores(ROOT, c, s); return t[:250] if c in TEST["finno"] and s == "devtest" else t


def documents(group, seed):
    langs = GROUPS[group]; docs = {c: S.documents(ROOT, c, w, seed, 3000) for c, w in langs.items()}
    if group == "finno":
        tests = {S.canonical(t) for p in bible().values() for r in p["texts"].values() for t in r}
        docs = {c: [t for t in d if not any(S.canonical(p) in tests for p in SPLIT.split(t))] for c, d in docs.items()}
    return docs


def mono_sentences(docs, seed):
    out = {}
    for c, d in docs.items():
        s = sorted({p.strip() for t in d for p in SPLIT.split(t) if 6 <= len(p.split()) <= 60})
        out[c] = [s[i] for i in np.random.default_rng([seed, zlib.crc32(c.encode())]).permutation(len(s))[:MONO]]
    return out


def all_texts():
    out = {}
    for g, langs in GROUPS.items():
        for c in langs:
            for s in ("dev", "devtest"): out[f"{c}|{s}"] = flores(c, s)
        for seed in SEEDS:
            for c, t in mono_sentences(documents(g, seed), seed).items(): out[f"{g}|{c}|mono{seed}"] = t
    for k, p in bible().items():
        for c, t in p["texts"].items(): out[f"{k}|{c}"] = t
    return out


def encoder(name, device):
    import torch
    from transformers import AutoModel, AutoTokenizer
    mid, pool, prefix = ENC[name]; hf = (OLD if name in ("LaBSE", "e5-small") else ROOT) / "hf"
    tok = AutoTokenizer.from_pretrained(mid, cache_dir=hf); net = AutoModel.from_pretrained(mid, cache_dir=hf).to(device).eval()
    if device != "cpu": net = net.half() if name == "BGE-M3" else net
    def go(texts, batch=64):
        order = np.argsort([len(t) for t in texts]); out = [None] * len(texts)
        with torch.inference_mode():
            for i in range(0, len(order), batch):
                idx = order[i:i + batch]; x = tok([prefix + texts[j] for j in idx], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
                h = net(**x); m = x["attention_mask"][..., None]
                v = h.pooler_output if pool == "pooler" else h.last_hidden_state[:, 0] if pool == "cls" else (h.last_hidden_state * m).sum(1) / m.sum(1)
                v = torch.nn.functional.normalize(v.float(), dim=1).cpu().numpy()
                for j, r in zip(idx, v): out[j] = r
        return np.array(out)
    return go


def encode(name):
    texts = all_texts(); go = encoder(name, "cuda"); uniq = sorted({t for v in texts.values() for t in v}); at = {t: i for i, t in enumerate(uniq)}; v = go(uniq)
    S.save(ROOT / "vec" / f"{name}.npz", {k: v[[at[t] for t in ts]] for k, ts in texts.items() if ts}, {}); S.log("ENCODED", name, len(uniq))


# ------------------------------------------------------------ scoring
def fold(m, b):
    if b == m.shape[1]: return m
    c = m.tocoo(); m = csr_matrix((c.data, (c.row, c.col % b)), shape=(m.shape[0], b)); m.sum_duplicates(); return m


class Pair:
    """Second vectors of two languages. stats: per language (bucket counts, article counts, articles)."""
    def __init__(self, bags, proj): self.bags, self.proj, self.B = bags, proj, proj.shape[0]; self.stat = {c: (np.asarray(m.sum(axis=0)).ravel(), np.asarray(m.getnnz(axis=0)).ravel(), m.shape[0]) for c, m in bags.items()}
    def weights(self, a, b):
        (fa, da, na), (fb, db, nb) = self.stat[a], self.stat[b]; return S.idf(da + db, na + nb), S.pair_weight(fa, fb)


def run(group, dev=False):
    """dev=True scores FLORES dev for the choices; otherwise the test sets with the chosen buckets and ranks."""
    vec = {e: np.load(ROOT / "vec" / f"{e}.npz") for e in ENC}; pick = None if dev else chosen()
    for seed in SEEDS[:1] if dev else SEEDS:
        out = ROOT / ("dev" if dev else "items") / f"{group}-{seed}.npz"
        if out.exists(): continue
        docs = documents(group, seed); codes = list(docs); mono = mono_sentences(docs, seed); split = "dev" if dev else "devtest"
        pairs = [p for p in combinations(codes, 2) if not dev or BAD & set(p)]
        sets = {split: ({c: flores(c, split) for c in codes}, pairs, lambda c: f"{c}|{split}")}
        if group == "finno":
            fix = lambda c: "rus_Cyrl" if c == "rus" else c; back = lambda c: "rus" if c == "rus_Cyrl" else c
            for k, p in bible().items(): sets[k] = ({fix(c): t for c, t in p["texts"].items()}, [(fix(a), fix(b)) for a, b in p["pairs"]], lambda c, k=k: f"{k}|{back(c)}")
        lex = S.Lexicon(docs); Mt = {c: lex.bags(t) for c, t in mono.items()}; Bs = BUCKETS if dev else [pick["buckets"]]
        H, Mo = {c: gram_bag([d[:600] for d in ds]) for c, ds in docs.items()}, {c: gram_bag(t) for c, t in mono.items()}
        P = {B: Pair({c: fold(m, B) for c, m in H.items()}, projection(B)) for B in Bs}; full = Bs[-1]; ranks = RANKS if dev else [pick["lir"]["h"]]
        Em = {e: {c: vec[e][f"{group}|{c}|mono{seed}"].astype(float) for c in codes} for e in ENC}
        Er = {e: {"centre": centre(m), "lsar": lsar(m), **{f"lir{r}": lir(m, r) for r in (RANKS if dev else [pick["lir"][e]])}} for e, m in Em.items()}
        res = {}
        for tag, (texts, prs, key) in sets.items():
            T = {c: gram_bag(t) for c, t in texts.items()}; Tt = {c: lex.bags(t) for c, t in texts.items()}
            E = {e: {c: vec[e][key(c)].astype(float) for c in texts} for e in ENC}
            for a, b in prs:
                put = lambda k, s: res.__setitem__(f"{tag}|{a}-{b}|{k}", S.credit(s).astype(np.float32)); V = {}
                for B in Bs:
                    i, w = P[B].weights(a, b); four = [fold(m, B) for m in (T[a], T[b], Mo[a], Mo[b])]
                    for n, u in (("h", i), ("hw", i * w)):
                        V[n if B == full else f"{n}@{B}"] = [hashed(m, u, P[B].proj) for m in four]
                        if B == full: V[n.replace("h", "s")] = [sparse_unit(m, u) for m in four]
                x, y, mx, my = V["h"]; mm = {a: mx, b: my}; every = {c: hashed(fold(Mo[c], full), i, P[full].proj) for c in codes}
                for n, fn in [("h_centre", centre(mm)), ("h_lsar", lsar(every))] + [(f"h_lir{r}", lir(mm, r)) for r in ranks]: V[n] = [fn[a](x), fn[b](y), fn[a](mx), fn[b](my)]
                tab = lex.table(lex.base * lex.weights(a, b)[0]); V["t"] = [unit(np.asarray(m @ tab)) for m in (Tt[a], Tt[b], Mt[a], Mt[b])]
                sim = {n: (dot(x, y), dot(mx, my).std()) for n, (x, y, mx, my) in V.items()}
                for n, (s, _) in sim.items(): put(n, s)
                for e in ENC:
                    base = E[e][a] @ E[e][b].T; sd = (Em[e][a] @ Em[e][b].T).std(); put(e, base); put(f"csls {e}", S.csls(base, 4))
                    for n, fn in Er[e].items(): put(f"{e} {n}", fn[a](E[e][a]) @ fn[b](E[e][b]).T)
                    for n, (s, sv) in sim.items():
                        for k in KAPPA:
                            total = base + k * sd / sv * s; put(f"{e}+{n}|{k}", total)
                            if n in ("h", "hw", "s", "sw") and not dev: put(f"csls {e}+{n}|{k}", S.csls(total, 4))
        S.save(out, res, dict(docs={c: len(d) for c, d in docs.items()}, mono={c: len(t) for c, t in mono.items()})); S.log("SCORED", group, seed, len(res))


def chosen(): return json.loads((ROOT / "chosen.json").read_text())


def choose():
    Z = [np.load(ROOT / "dev" / f"{g}-{SEEDS[0]}.npz") for g in DEV]
    keys = [(z, k) for z in Z for k in z.files if k != "meta"]; names = {}
    for z, k in keys: names.setdefault(k.split("|", 2)[2], []).append(float(z[k].mean()))
    m = {k: 100 * float(np.mean(v)) for k, v in names.items()}
    second = sorted({k.split("+", 1)[1].split("|")[0] for k in m if "+" in k and not k.startswith("csls")}); best = {}
    for n in second:
        t = {k: np.mean([m[f"{e}+{n}|{k}"] for e in ENC]) for k in KAPPA}; best[n] = (max(t, key=t.get), max(t.values()), {k: round(v, 2) for k, v in t.items()})
    name = lambda n, B: n if B == BIG else f"{n}@{B}"
    b = {B: best[name("hw", B)][1] for B in BUCKETS}; B = min(x for x in BUCKETS if b[x] >= max(b.values()) - 0.1)
    kap = {n: best[n][0] for n in second if "@" not in n}; kap.update({n: best[name(n, B)][0] for n in ("h", "hw")})
    lr = {"h": max(RANKS, key=lambda r: best[f"h_lir{r}"][1]), **{e: max(RANKS, key=lambda r: m[f"{e} lir{r}"]) for e in ENC}}
    own = {e: {n: max(KAPPA, key=lambda k: m[f"{e}+{name(n, B)}|{k}"]) for n in ("h", "hw")} for e in ENC}
    rm = {n: best[n][1] for n in (name("h", B), "h_centre", f"h_lir{lr['h']}", "h_lsar")}
    out = dict(buckets=B, kappa=kap, lir=lr, best_without_w=max(rm, key=rm.get).split("@")[0], per_encoder_kappa=own, dev=best, dev_alone={k: round(v, 2) for k, v in m.items() if "+" not in k})
    (ROOT / "chosen.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("arg", nargs="?"); a = ap.parse_args()
    {"fetch": lambda _: fetch(), "encode": encode, "dev": lambda g: run(g, True), "run": run, "choose": lambda _: choose()}[a.stage](a.arg)
