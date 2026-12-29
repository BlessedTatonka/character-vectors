"""Means and paired contrasts of all scored sets. Writes report.json and prints it."""
import json
from itertools import combinations
import numpy as np
import pairs as X
from pairs import S, ROOT, ENC, SEEDS, BAD, TEST, DEV
C = X.chosen(); K = C["kappa"]; LIR = f"h_lir{C['lir']['h']}"; SECOND = ["hw", "h", "h_centre", LIR, "h_lsar", "t", "s", "sw"]
SIX = [c for c in TEST["finno"] if c != "rus_Cyrl"]; P15 = list(combinations(SIX, 2)); RU = [(c, "rus_Cyrl") for c in SIX]
Z = {(g, s): np.load(ROOT / "items" / f"{g}-{s}.npz") for g in X.GROUPS for s in SEEDS}; B = json.loads((S.HERE / "samples.json").read_text())
urls = S.article_urls(ROOT, "devtest"); sets = {
    "finno": ([("finno", "devtest", p) for p in P15], urls[:250]), "finno_rus": ([("finno", "devtest", p) for p in RU], urls[:250]),
    "bible": ([("finno", "bible", p) for p in P15], B["bible"]["groups"]), "fresh": ([("finno", "fresh", p) for p in P15], B["fresh"]["groups"]), "bible_rus": ([("finno", "bible_rus", p) for p in RU], B["bible_rus"]["groups"]),
    "tatoeba": ([("finno", t, (t.split("_")[1], "rus_Cyrl")) for t in ("tt_udm", "tt_mhr", "new_udm", "new_mhr")], list(range(4000)))}
for name, groups in (("new", ("italy", "indic", "west_slavic", "baltic")), ("dev_languages", tuple(DEV))):
    for kind in ("unknown", "known"): sets[f"{name}_{kind}"] = ([(g, "devtest", p) for g in groups for p in combinations(X.GROUPS[g], 2) if bool(BAD & set(p)) == (kind == "unknown")], urls)
for g in ("italy", "indic", "west_slavic", "baltic"): sets[g] = ([(g, "devtest", p) for p in combinations(TEST[g], 2) if BAD & set(p)], urls)
out = {"chosen": {k: C[k] for k in ("buckets", "kappa", "lir", "best_without_w", "per_encoder_kappa")}}


def main():
    for t, (ps, groups) in sets.items():
        def get(m):
            rows = [np.array([Z[g, s][f"{tag}|{a}-{b}|{m}"] for s in SEEDS], dtype=float) for g, tag, (a, b) in ps]
            return np.concatenate(rows, axis=-1)[None] if t == "tatoeba" else np.array(rows)
        r = out[t] = dict(pairs=len(ps), means={}, contrasts={}); cache = {}
        def val(m):
            if m not in cache: cache[m] = get(m)
            return cache[m]
        plus = lambda e, n, pre="": f"{pre}{e}+{n}|{K[n]}"
        def contrast(name, x, y): r["contrasts"][name] = S.bootstrap(x - y, groups) + [f"{int((x.mean(axis=tuple(range(1, x.ndim))) > y.mean(axis=tuple(range(1, y.ndim)))).sum())}/{len(x)}"]
        for n in SECOND: r["means"][n] = 100 * val(n).mean()
        for e in ENC:
            r["means"][e] = 100 * val(e).mean(); r["means"]["csls " + e] = 100 * val("csls " + e).mean()
            for q in ("centre", "lsar", f"lir{C['lir'][e]}"): r["means"][f"{e} {q}"] = 100 * val(f"{e} {q}").mean(); contrast(f"{e} {q} - {e}", val(f"{e} {q}"), val(e))
            for n in SECOND: r["means"][f"{e}+{n}"] = 100 * val(plus(e, n)).mean()
            r["means"][f"{e}+hw own kappa"] = 100 * val(f"{e}+hw|{C['per_encoder_kappa'][e]['hw']}").mean()
            for n in ("hw", "h", "s", "sw"): r["means"][f"csls {e}+{n}"] = 100 * val(plus(e, n, "csls ")).mean()
            contrast(f"{e}+hw - {e}", val(plus(e, "hw")), val(e)); contrast(f"csls {e}+hw - {e}", val(plus(e, "hw", "csls ")), val("csls " + e))
            for n in SECOND[1:]: contrast(f"{e}+hw - {e}+{n}", val(plus(e, "hw")), val(plus(e, n)))
        contrast("all+hw - all", np.mean([val(plus(e, "hw")) for e in ENC], axis=0), np.mean([val(e) for e in ENC], axis=0))
        for n in SECOND[1:]:
            contrast(f"all+hw - all+{n}", np.mean([val(plus(e, "hw")) for e in ENC], axis=0), np.mean([val(plus(e, n)) for e in ENC], axis=0)); contrast(f"hw - {n}", val("hw"), val(n))
        contrast("csls all+hw - all+h", np.mean([val(plus(e, "hw", "csls ")) for e in ENC], axis=0), np.mean([val(plus(e, "h", "csls ")) for e in ENC], axis=0))
        r["kappa_curve"] = {e: {k: 100 * val(f"{e}+hw|{k}").mean() for k in X.KAPPA} for e in ENC}
        r["by_pair"] = {e: {f"{a}-{b}": [100 * get_mean(e, g, tag, a, b), 100 * get_mean(plus(e, "hw"), g, tag, a, b)] for g, tag, (a, b) in ps} for e in ENC}
    c = lambda t, k: out[t]["contrasts"][k]; best = C["best_without_w"]
    out["primary"] = dict(practice={e: c("finno", f"{e}+hw - {e}")[:3] for e in ENC}, weight=[best, c("finno", f"all+hw - all+{best}")[:3]],
        transfer={e: [c("new_unknown", f"{e}+hw - {e}")[:3], c("new_known", f"{e}+hw - {e}")[:3]] for e in ENC})
    (ROOT / "report.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["chosen"])); print(json.dumps(out["primary"], indent=1))
    for t in sets:
        m = out[t]["means"]; print("\n##", t, out[t]["pairs"], "alone", {n: round(m[n], 2) for n in SECOND})
        for e in ENC: print("  %-9s %.2f csls %.2f | %s | own %.2f csls+hw %.2f | %s" % (e, m[e], m["csls " + e], " ".join(f"{n} {m[f'{e}+{n}']:.2f}" for n in SECOND), m[f"{e}+hw own kappa"], m[f"csls {e}+hw"], " ".join(f"{k.split()[1]} {v:.2f}" for k, v in m.items() if k.startswith(e + " "))))
        for k, v in out[t]["contrasts"].items():
            if k.startswith("all") or k.startswith("hw") or k.startswith("csls all") or k.endswith("hw - " + k.split("+")[0]): print("    %-28s %+.2f [%.2f; %.2f] %s" % (k, *v))


def get_mean(m, g, tag, a, b): return float(np.mean([Z[g, s][f"{tag}|{a}-{b}|{m}"].mean() for s in SEEDS]))


if __name__ == "__main__": main()
