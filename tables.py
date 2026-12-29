"""Tables 2-4 of the article from the per-query results in results/. Needs numpy only.

python tables.py      prints the tables and compares every cell with results/article-numbers.json
"""
import json
from itertools import combinations
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent / "results"
SAMPLES = json.loads((Path(__file__).resolve().parent / "experiments/samples.json").read_text())
PLAN = json.loads((Path(__file__).resolve().parent / "experiments/plan.json").read_text())
SEEDS, NEW, BAD = PLAN["fixed"]["seeds"], ("italy", "indic", "west_slavic", "baltic"), set(PLAN["unsupported_by_labse"])
NAMES = {"LaBSE": "LaBSE", "BGE-M3": "BGE-M3", "e5-base": "E5-base", "e5-small": "E5-small", "MiniLM": "MiniLM"}
SIX = [c for c in PLAN["groups"]["test"]["finno"] if c != "rus_Cyrl"]; FIFTEEN = list(combinations(SIX, 2)); RUSSIAN = [(c, "rus_Cyrl") for c in SIX]
FLORES, BIBLE = SAMPLES["flores_articles"], SAMPLES["bible"]["groups"]
# name of the set: (result file, tags whose queries are joined, language pair), resampling units of the queries
SETS = {"finno": ("1. Финно-угорские, FLORES", [("finno", ["devtest"], p) for p in FIFTEEN], FLORES[:250]),
        "finno_rus": ("2. С русским языком, FLORES", [("finno", ["devtest"], p) for p in RUSSIAN], FLORES[:250]),
        "bib": ("3. Финно-угорские, FinugorBib", [("finno", ["bible", "fresh"], p) for p in FIFTEEN], BIBLE + SAMPLES["fresh"]["groups"]),
        "bible_rus": ("4. С русским языком, FinugorBib", [("finno", ["bible_rus"], p) for p in RUSSIAN], BIBLE),
        "tatoeba": ("5. С русским языком, Tatoeba", [("finno", [t], (t.split("_")[1], "rus_Cyrl")) for t in ("tt_udm", "tt_mhr", "new_udm", "new_mhr")], list(range(4000))),
        "new_unknown": ("6. Другие языки, FLORES", [(g, ["devtest"], p) for g in NEW for p in combinations(PLAN["groups"]["test"][g], 2) if BAD & set(p)], FLORES)}
METHODS = {"plain": "Вектор энкодера", "centre": "Вычитание среднего вектора языка", "lsar": "LSAR", "lir": "LIR", "plain+h": "Объединенный вектор без w", "plain+hw": "Объединенный вектор с w",
           "lir+h": "LIR и символьный вектор без w", "lir+hw": "LIR и символьный вектор с w", "plain+sw": "Энкодер и точный поиск n-грамм с w", "lir+sw": "LIR и точный поиск n-грамм с w"}


def interval(d, groups, resamples=5000, seed=4721):
    """95% interval of a mean paired difference, in points; whole groups of queries are resampled."""
    v = d.reshape(-1, d.shape[-1]).mean(axis=0); _, g = np.unique(np.asarray(groups), return_inverse=True); total, size = np.bincount(g, v), np.bincount(g)
    pick = np.random.default_rng(seed).integers(0, len(size), (resamples, len(size)))
    return 100 * np.percentile(total[pick].sum(axis=1) / size[pick].sum(axis=1), [2.5, 97.5])


def show(title, head, rows):
    print(f"\n{title}\n"); w = [max(len(str(r[i])) for r in [head, *rows]) for i in range(len(head))]
    for r in (head, *rows): print("  ".join(str(x).ljust(w[0]) if i == 0 else str(x).rjust(w[i]) for i, x in enumerate(r)))


def main():
    Z = {(g, s): np.load(ROOT / "stack/test" / f"{g}-{s}.npz") for g in ("finno", *NEW) for s in SEEDS}; paper = json.loads((ROOT / "article-numbers.json").read_text()); gap = 0.0

    def get(t, method):
        rows = [np.concatenate([np.array([Z[g, s][f"{tag}|{a}-{b}|{method}"] for s in SEEDS], dtype=float) for tag in tags], axis=-1) for g, tags, (a, b) in SETS[t][1]]
        return np.concatenate(rows, axis=-1)[None] if t == "tatoeba" else np.array(rows)  # pair, seed, direction, query
    first, second, V = [], {m: [name] for m, name in METHODS.items()}, {}
    for t, (name, _, groups) in SETS.items():
        row = [name]
        for m in METHODS:
            for e in NAMES: V[e, m] = get(t, f"{e} {m}"); gap = max(gap, abs(100 * V[e, m].mean() - paper["sets"][t]["means"][f"{e} {m}"]))
            second[m].append(f"{100 * np.mean([V[e, m].mean() for e in NAMES]):.2f}")
        for e in NAMES:
            low, high = interval(V[e, "plain+hw"] - V[e, "plain"], groups); old = paper["sets"][t]["gains"][f"{e} plain+hw - plain"]; gap = max(gap, abs(low - old[1]), abs(high - old[2]))
            row.append(f"{100 * V[e, 'plain'].mean():.2f} / {100 * V[e, 'plain+hw'].mean():.2f}{'*' if low <= 0 else ' '}")
        first.append(row)
    show("Таблица 2. Исходный энкодер / объединенный вектор с w, доля верных первых ответов, %. Звездочка: интервал прироста включает нуль", ["Набор", *NAMES.values()], first)
    show("Таблица 3. Способы адаптации в среднем по пяти энкодерам, %", ["Способ", *[f"Набор {i}" for i in range(1, 7)]], second.values())
    pool, lir, third = np.load(ROOT / "items/pool.npz"), np.load(ROOT / "items/pool-lir.npz"), []
    for e, name in NAMES.items():
        row = [name]
        for z, m, key in ((pool, e, "base"), (pool, f"{e}+hw", "plus"), (lir, f"{e} lir", "lir"), (lir, f"{e} lir+hw", "lir_plus")):
            v = 100 * np.array([[z[f"{a}>{b}|{m}|{s}"] for s in SEEDS] for a, b in RUSSIAN], dtype=float).mean(axis=(0, 1, 3)); row.append(f"{v[0]:.2f} / {v[1]:.2f}")
            gap = max(gap, *[abs(v[i] - paper["curves"]["pool"]["finno_rus"][e][k][key]) for i, k in enumerate(("first", "ten"))])
        third.append(row)
    show("Таблица 4. Поиск среди 100 250 русских предложений: первое место / первая десятка, %", ["Энкодер", "Вектор энкодера", "Объединенный вектор", "LIR", "LIR и символьный вектор"], third)
    print(f"\nНаибольшее расхождение с числами статьи: {gap:.6f} п. п."); assert gap < 1e-3


if __name__ == "__main__": main()
