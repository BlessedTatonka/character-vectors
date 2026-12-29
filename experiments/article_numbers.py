"""All numbers of the article in one file: article-numbers.json. Needs the results of run.sh, report.py and summary.py.

FinugorBib is one set here: the 500 verses of both samples, resampled by chapter.
"""
import json
import numpy as np
import pairs as X
import report as R
from pairs import S, ROOT, ENC, SEEDS
T = {(g, s): np.load(ROOT / "stack/test" / f"{g}-{s}.npz") for g in ("finno", "italy", "indic", "west_slavic", "baltic") for s in SEEDS}; OLD = R.Z
rename = {"finno": "finno", "finno_rus": "finno_rus", "bible_rus": "bible_rus", "tatoeba": "tatoeba", "new_unknown": "new_unknown", "new_known": "new_known", "baltic": "baltic", "italy": "italy", "indic": "indic", "west_slavic": "west_slavic"}
SETS = {k: R.sets[k] for k in rename}; SETS["bib"] = ([("finno", ("bible", "fresh"), p) for p in R.P15], list(R.B["bible"]["groups"]) + list(R.B["fresh"]["groups"]))
ROWS = [q + n for q in ("plain", "centre", "lsar", "lir") for n in ("", "+h", "+hw", "+s", "+sw")]


def by_pair(x): return x.reshape(len(x), -1).mean(axis=1)


def main():
    print("chapters", len(set(R.B["bible"]["groups"])), len(set(R.B["fresh"]["groups"])), len(set(SETS["bib"][1])), "largest gap to report.py", end=" "); out, gap = {}, 0
    for t, (ps, groups) in SETS.items():
        def get(z, m):
            one = lambda g, tag, a, b: np.array([z[g, s][f"{tag}|{a}-{b}|{m}"] for s in SEEDS], dtype=float)
            rows = [np.concatenate([one(g, x, a, b) for x in tag], axis=-1) if isinstance(tag, tuple) else one(g, tag, a, b) for g, tag, (a, b) in ps]
            return np.concatenate(rows, axis=-1)[None] if t == "tatoeba" else np.array(rows)
        V = {(pre, e, r): get(T, f"{pre}{e} {r}") for pre in ("", "csls ") for e in ENC for r in ROWS}
        for pre in ("", "csls "):
            for r in ROWS: V[pre, "all", r] = np.mean([V[pre, e, r] for e in ENC], axis=0)
        alone = {n: 100 * get(OLD, n).mean() for n in ("h", "hw", "h_centre", "s", "sw", "t")}
        gap = max(gap, *[abs(100 * (V["", e, "plain"].mean() - get(OLD, e).mean())) for e in ENC], *[abs(100 * (V["", e, "plain+hw"].mean() - get(OLD, f"{e}+hw|{R.K['hw']}").mean())) for e in ENC])
        d = lambda pre, e, a, b: S.bootstrap(V[pre, e, a] - V[pre, e, b], groups) + [f"{int((by_pair(V[pre, e, a]) > by_pair(V[pre, e, b])).sum())}/{len(V[pre, e, a])}"]
        out[t] = dict(pairs=len(ps), queries=int(V["", "all", "plain"].shape[-1]), alone=alone, means={f"{pre}{e} {r}": 100 * float(v.mean()) for (pre, e, r), v in V.items()},
            gains={f"{pre}{e} {a} - {b}": d(pre, e, a, b) for pre in ("", "csls ") for e in ("all", *ENC) for a, b in (("plain+hw", "plain"), ("lir+hw", "lir"), ("lir+hw", "plain"), ("lir+hw", "plain+hw"), ("lir", "plain"), ("plain+hw", "plain+h"), ("lir+hw", "lir+h"), ("plain+hw", "lir"), ("lir+hw", "lir+sw"), ("plain+hw", "plain+sw"))})
    print("%.6f" % gap); assert gap < 1e-4
    old = json.loads((ROOT / "report.json").read_text())
    res = dict(chosen=json.loads((ROOT / "chosen.json").read_text()), stack_kappa=json.loads((ROOT / "stack/chosen.json").read_text()), sets=out, primary=old["primary"], against_variants={k: v for k, v in old["finno"]["contrasts"].items() if k.startswith("all") or k.startswith("hw")},
        curves=json.loads((ROOT / "curves-report.json").read_text()), figure_base=out["finno"]["means"]["all plain"], bench={p.stem: json.loads(p.read_text()) for p in sorted((ROOT / "bench").glob("*.json"))} if (ROOT / "bench").exists() else {})
    if (ROOT / "example.json").exists(): res["example"] = json.loads((ROOT / "example.json").read_text())
    (ROOT / "article-numbers.json").write_text(json.dumps(res, indent=1, default=float))
    for t, r in out.items():
        m, g = r["means"], r["gains"]; print("\n##", t, r["pairs"], r["queries"], {k: round(v, 2) for k, v in r["alone"].items()})
        for e in ("all", *ENC): print("  %-9s" % e, " ".join(f"{q} {m[f'{e} {q}']:.2f}" for q in ("plain", "centre", "lsar", "lir", "plain+h", "plain+hw", "lir+h", "lir+hw", "lir+sw", "plain+sw")), "| csls", " ".join(f"{q} {m[f'csls {e} {q}']:.2f}" for q in ("plain", "lir", "plain+hw", "lir+hw", "lir+sw")))
        for e in ("all", *ENC): print("    %-9s" % e, " | ".join("%s %+.2f [%.2f; %.2f] %s" % (k.split(" ", 1)[1], *g[k]) for k in g if k.startswith(e + " ") and any(k.endswith(x) for x in ("plain+hw - plain", "lir+hw - lir", "lir+hw - plain", "plain+hw - lir"))))
        print("    csls all", " | ".join("%s %+.2f [%.2f; %.2f] %s" % (k[9:], *g[k]) for k in g if k.startswith("csls all")))


if __name__ == "__main__": main()
