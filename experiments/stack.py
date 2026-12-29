"""Language removal on the encoder together with the second vector. Plan: plan-stack.json.

python experiments/stack.py dev GROUP | choose | run GROUP | report
"""
import json, sys
from itertools import combinations
import numpy as np
import pairs as X
from pairs import S, ROOT, ENC, SEEDS, KAPPA, BAD, DEV, TEST
BASE, SECOND, OUT = ("plain", "centre", "lir", "lsar"), ("h", "hw", "s", "sw"), ROOT / "stack"


def run(group, dev):
    vec = {e: np.load(ROOT / "vec" / f"{e}.npz") for e in ENC}; pick = X.chosen(); B = pick["buckets"]; proj = X.projection(B); kap = None if dev else json.loads((OUT / "chosen.json").read_text())
    for seed in SEEDS[:1] if dev else SEEDS:
        out = OUT / ("dev" if dev else "test") / f"{group}-{seed}.npz"
        if out.exists(): continue
        docs = X.documents(group, seed); codes = list(docs); mono = X.mono_sentences(docs, seed); split = "dev" if dev else "devtest"; key = lambda c, t: f"{c}|{t}"
        sets = {split: ({c: X.flores(c, split) for c in codes}, [p for p in combinations(codes, 2) if not dev or BAD & set(p)], lambda c: f"{c}|{split}")}
        if group == "finno":
            fix = lambda c: "rus_Cyrl" if c == "rus" else c; back = lambda c: "rus" if c == "rus_Cyrl" else c
            for k, p in X.bible().items(): sets[k] = ({fix(c): t for c, t in p["texts"].items()}, [(fix(a), fix(b)) for a, b in p["pairs"]], lambda c, k=k: f"{k}|{back(c)}")
        P = X.Pair({c: X.gram_bag([d[:600] for d in ds], B) for c, ds in docs.items()}, proj); Mo = {c: X.gram_bag(t, B) for c, t in mono.items()}
        M = {e: {c: vec[e][f"{group}|{c}|mono{seed}"].astype(float) for c in codes} for e in ENC}; same = {c: (lambda v: v) for c in codes}
        F = {e: {"plain": same, "centre": X.centre(m), "lir": X.lir(m, pick["lir"][e]), "lsar": X.lsar(m)} for e, m in M.items()}
        MF = {e: {b: {c: F[e][b][c](M[e][c]) for c in codes} for b in BASE} for e in ENC}; res = {}
        for tag, (texts, prs, key) in sets.items():
            T = {c: X.gram_bag(t, B) for c, t in texts.items()}; E = {e: {b: {c: F[e][b][c](vec[e][key(c)].astype(float)) for c in texts} for b in BASE} for e in ENC}
            for a, b in prs:
                put = lambda k, s: res.update({f"{tag}|{a}-{b}|{k}": S.credit(s).astype(np.float32), f"{tag}|{a}-{b}|csls {k}": S.credit(S.csls(s, 4)).astype(np.float32)})
                i, w = P.weights(a, b); sim = {}
                for n, f, u in (("h", 1, i), ("hw", 1, i * w), ("s", 0, i), ("sw", 0, i * w)):
                    x, y, mx, my = [X.hashed(m, u, proj) if f else X.sparse_unit(m, u) for m in (T[a], T[b], Mo[a], Mo[b])]; sim[n] = X.dot(x, y), X.dot(mx, my).std()
                for e in ENC:
                    for q in BASE:
                        s0 = E[e][q][a] @ E[e][q][b].T; sd = (MF[e][q][a] @ MF[e][q][b].T).std(); put(f"{e} {q}", s0)
                        for n, (s, sv) in sim.items():
                            for k in KAPPA if dev else [kap[f"{q}+{n}"]]: put(f"{e} {q}+{n}" + (f"|{k}" if dev else ""), s0 + k * sd / sv * s)
        S.save(out, res, {}); S.log("STACK", group, seed, len(res))


def choose():
    m = {}
    for g in DEV:
        with np.load(OUT / "dev" / f"{g}-17.npz") as z:
            for k in z.files:
                if k != "meta": m.setdefault(k.split("|", 2)[2], []).append(z[k].mean())
    m = {k: 100 * np.mean(v) for k, v in m.items()}; out = {}
    for q in BASE:
        for n in SECOND: out[f"{q}+{n}"] = max(KAPPA, key=lambda k: np.mean([m[f"{e} {q}+{n}|{k}"] for e in ENC]))
        print(q, "alone %.2f csls %.2f" % (np.mean([m[f"{e} {q}"] for e in ENC]), np.mean([m[f"csls {e} {q}"] for e in ENC])), {n: (out[f"{q}+{n}"], round(np.mean([m[f"{e} {q}+{n}|{out[f'{q}+{n}']}"] for e in ENC]), 2), round(np.mean([m[f"csls {e} {q}+{n}|{out[f'{q}+{n}']}"] for e in ENC]), 2)) for n in SECOND})
    (OUT / "chosen.json").write_text(json.dumps(out, indent=1))


def report():
    import report as R
    Z = {(g, s): np.load(OUT / "test" / f"{g}-{s}.npz") for g in TEST for s in SEEDS}; out = {}
    for t, (ps, groups) in R.sets.items():
        if t.startswith("dev"): continue
        def get(m):
            rows = [np.array([Z[g, s][f"{tag}|{a}-{b}|{m}"] for s in SEEDS], dtype=float) for g, tag, (a, b) in ps]; return np.concatenate(rows, axis=-1)[None] if t == "tatoeba" else np.array(rows)
        V = {f"{pre}{e} {q}{n}": get(f"{pre}{e} {q}{n}") for pre in ("", "csls ") for e in ENC for q in BASE for n in ("", *["+" + x for x in SECOND])}
        for pre in ("", "csls "):
            for q in BASE:
                for n in ("", *["+" + x for x in SECOND]): V[f"{pre}all {q}{n}"] = np.mean([V[f"{pre}{e} {q}{n}"] for e in ENC], axis=0)
        r = out[t] = dict(means={k: 100 * float(v.mean()) for k, v in V.items()}, contrasts={})
        for pre in ("", "csls "):
            for e in ("all", *ENC):
                for a, b in (("lir+hw", "lir"), ("lir+hw", "plain+hw"), ("lir+hw", "lir+h"), ("lir+hw", "plain"), ("plain+hw", "plain"), ("plain+hw", "lir"), ("lir", "plain"), ("lir+hw", "lir+sw"), ("lsar+hw", "lsar"), ("centre+hw", "centre")):
                    r["contrasts"][f"{pre}{e} {a} - {b}"] = S.bootstrap(V[f"{pre}{e} {a}"] - V[f"{pre}{e} {b}"], groups)
        print("\n##", t)
        for pre in ("", "csls "):
            for e in ("all", *ENC): print("  %-14s" % (pre + e), " | ".join(q + " " + " ".join("%s%.2f" % (n + ":" if n else "", r["means"][f"{pre}{e} {q}{n}"]) for n in ("", *["+" + x for x in SECOND])) for q in BASE))
            for k in [k for k in r["contrasts"] if k.startswith(pre + "all") or (k.endswith("lir+hw - lir") and k.startswith(pre) and (pre or not k.startswith("csls")))]: print("    %-34s %+.2f [%.2f; %.2f]" % (k, *r["contrasts"][k]))
    (ROOT / "stack-report.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]; {"dev": lambda: run(a[1], True), "run": lambda: run(a[1], False), "choose": choose, "report": report}[a[0]]()
