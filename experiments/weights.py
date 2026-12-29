"""Weight tables of the test language pairs and the scale of every encoder, seed 17.

python experiments/weights.py GROUP      writes weights/A-B.npz and results/scales/GROUP.json
python experiments/weights.py merge      joins the scales into weights/scales.json
With the vectors of pairs.py encode in results/vec the stored half-precision weights are checked against results/.
"""
import json, sys
from itertools import combinations
import numpy as np
import pairs as X
from pairs import S, ROOT, ENC
from static_encoder_lab.character_vectors import CharacterVectors
OUT, SEED = S.HERE.parent / "weights", 17


def make(group):
    pick, two = X.chosen(), json.loads((ROOT / "stack/chosen.json").read_text()); B = pick["buckets"]; docs = X.documents(group, SEED); mono = X.mono_sentences(docs, SEED); codes = list(docs)
    P = X.Pair({c: X.gram_bag([d[:600] for d in ds], B) for c, ds in docs.items()}, X.projection(B)); vec = {e: np.load(ROOT / "vec" / f"{e}.npz") for e in ENC}
    first, stack = np.load(ROOT / "items" / f"{group}-{SEED}.npz"), np.load(ROOT / "stack/test" / f"{group}-{SEED}.npz"); OUT.mkdir(exist_ok=True); scales, gaps = {}, []
    M = {e: {c: vec[e][f"{group}|{c}|mono{SEED}"].astype(float) for c in codes} for e in ENC}; F = {e: X.lir(M[e], pick["lir"][e]) for e in ENC}
    for a, b in combinations(codes, 2):
        i, w = P.weights(a, b); name = f"{a}-{b}"; CharacterVectors(i * w, X.D).save(OUT / f"{name}.npz"); model = CharacterVectors.load(OUT / f"{name}.npz")
        own = (model.encode(mono[a]).astype(float) @ model.encode(mono[b]).astype(float).T).std(); v = model.encode(X.flores(a, "devtest")).astype(float) @ model.encode(X.flores(b, "devtest")).astype(float).T; scales[name] = {}
        for e in ENC:
            Ea, Eb = [vec[e][f"{c}|devtest"].astype(float) for c in (a, b)]; fa, fb = F[e][a], F[e][b]
            k = {"encoder": pick["kappa"]["hw"] * (M[e][a] @ M[e][b].T).std() / own, "lir": two["lir+hw"] * (fa(M[e][a]) @ fb(M[e][b]).T).std() / own}; scales[name][e] = {n: float(x) for n, x in k.items()}
            for s, old in ((Ea @ Eb.T + k["encoder"] * v, first[f"devtest|{name}|{e}+hw|{pick['kappa']['hw']}"]), (fa(Ea) @ fb(Eb).T + k["lir"] * v, stack[f"devtest|{name}|{e} lir+hw"])):
                new = S.credit(s); gaps.append((abs(100 * (new.mean() - old.mean())), int((abs(new - old) > 1e-6).sum()), new.size))
    (ROOT / "scales").mkdir(exist_ok=True); (ROOT / "scales" / f"{group}.json").write_text(json.dumps(scales)); g = np.array(gaps)
    S.log(group, len(scales), "pairs; largest gap of a pair to results/ %.3f points, mean gap %.4f, answers changed %d of %d" % (g[:, 0].max(), g[:, 0].mean(), g[:, 1].sum(), g[:, 2].sum()))


def merge(): out = {k: v for g in X.TEST for k, v in json.loads((ROOT / "scales" / f"{g}.json").read_text()).items()}; (OUT / "scales.json").write_text(json.dumps(out, indent=1) + "\n"); print(len(out), "pairs")


if __name__ == "__main__": merge() if sys.argv[1] == "merge" else make(sys.argv[1])
