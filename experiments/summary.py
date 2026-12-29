"""Curves over dimension and corpus size, and search in the large pool. Writes curves-report.json."""
import json
import numpy as np
import pairs as X
from pairs import S, ROOT, ENC, SEEDS
from extra import PAIRS
urls = S.article_urls(ROOT, "devtest")[:250]; out = {}
for kind in ("dims", "corpus"):
    z = np.load(ROOT / "items" / f"{kind}.npz"); values = json.loads(str(z["meta"]))["values"]; out[kind] = {}
    for t, ps in PAIRS.items():
        get = lambda v, m: np.array([[z[f"{a}-{b}|{v}|{m}|{s}"] for s in SEEDS] for a, b in ps], dtype=float)
        for v in values:
            r = out[kind].setdefault(t, {})[v] = {m: 100 * float(get(v, m).mean()) for m in ("h", "hw", *[f"{e}+{n}" for e in ENC for n in ("h", "hw")])}
            for n in ("h", "hw"): r[f"all+{n}"] = float(np.mean([r[f"{e}+{n}"] for e in ENC]))
            r["all: hw - h"] = S.bootstrap(np.mean([get(v, f"{e}+hw") - get(v, f"{e}+h") for e in ENC], axis=0), urls)
        print(kind, t); [print("  %-6s" % v, "alone h %.2f hw %.2f | all h %.2f hw %.2f | LaBSE hw %.2f | w gain %+.2f [%.2f; %.2f]" % (r["h"], r["hw"], r["all+h"], r["all+hw"], r["LaBSE+hw"], *r["all: hw - h"])) for v, r in out[kind][t].items()]
z, zl = np.load(ROOT / "items/pool.npz"), np.load(ROOT / "items/pool-lir.npz"); print("pool", str(z["meta"])); out["pool"] = {"sizes": json.loads(str(z["meta"]))}
for t, ps in PAIRS.items():
    dirs = [(a, b) for a, b in ps] + ([(b, a) for a, b in ps] if t == "finno" else [])
    get = lambda m: np.array([[(zl if " lir" in m else z)[f"{a}>{b}|{m}|{s}"] for s in SEEDS] for a, b in dirs], dtype=float)  # pair, seed, {first, first ten}, query
    r = out["pool"][t] = {}
    for e in ENC:
        x, y, h, l, lh = get(e), get(f"{e}+hw"), get(f"{e}+h"), get(f"{e} lir"), get(f"{e} lir+hw")
        r[e] = {k: dict(base=100 * x[:, :, i].mean(), plus=100 * y[:, :, i].mean(), without_w=100 * h[:, :, i].mean(), gain=S.bootstrap(y[:, :, i] - x[:, :, i], urls), lir=100 * l[:, :, i].mean(), lir_plus=100 * lh[:, :, i].mean(), lir_gain=S.bootstrap(lh[:, :, i] - l[:, :, i], urls), w_gain=S.bootstrap(y[:, :, i] - h[:, :, i], urls)) for i, k in enumerate(("first", "ten"))}
        print(t, e, {k: "%.2f -> %.2f (no w %.2f) %+.2f [%.2f; %.2f], lir %.2f -> %.2f %+.2f [%.2f; %.2f]" % (v["base"], v["plus"], v["without_w"], *v["gain"], v["lir"], v["lir_plus"], *v["lir_gain"]) for k, v in r[e].items()})
    M = {k: np.mean([get(f"{e}{k}") for e in ENC], axis=0) for k in ("", "+hw", " lir", " lir+hw")}
    r["all"] = {k: dict(gain=S.bootstrap((M["+hw"] - M[""])[:, :, i], urls), lir_gain=S.bootstrap((M[" lir+hw"] - M[" lir"])[:, :, i], urls)) for i, k in enumerate(("first", "ten"))}; print(t, "all", r["all"])
    v = get("hw"); r["alone"] = [100 * v[:, :, i].mean() for i in (0, 1)]; print(t, "alone", r["alone"])
(ROOT / "curves-report.json").write_text(json.dumps(out, indent=1, default=float))
