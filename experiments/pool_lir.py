"""Large pool with LIR on the encoder, without and with the second vector. Settings: chosen.json and stack/chosen.json, nothing is tuned here."""
import json
import numpy as np
import pairs as X
from pairs import S, ROOT, ENC, SEEDS
from extra import PAIRS, SIX, RU, pools, setup, ranks


def main():
    P_, B, C = pools(), X.chosen()["buckets"], X.chosen(); K = json.loads((ROOT / "stack/chosen.json").read_text())["lir+hw"]; T = {c: X.flores(c, "devtest") for c in (*SIX, RU)}; res = {}
    G = {c: X.gram_bag(T[c] + P_[c], B) for c in T}; vec = {e: np.load(ROOT / "vec" / f"{e}.npz") for e in ENC}; far = {e: np.load(ROOT / "poolvec" / f"{e}.npz") for e in ENC}
    full = {e: {c: np.concatenate([vec[e][f"{c}|devtest"], far[e][c]]).astype(np.float32) for c in T} for e in ENC}
    for seed in SEEDS:
        docs, mono, P = setup(seed); M = {c: X.gram_bag(t, B) for c, t in mono.items()}; V, sv = {}, {}
        for a, b in PAIRS["finno"] + PAIRS["finno_rus"]:
            i, w = P.weights(a, b); x, y, mx, my = [X.hashed(m, i * w, P.proj).astype(np.float32) for m in (G[a], G[b], M[a], M[b])]; V[a, b] = x[:250] @ y.T; sv[a, b] = (mx @ my.T).std()
            if b != RU: V[b, a] = y[:250] @ x.T; sv[b, a] = sv[a, b]
        for e in ENC:
            m = {c: vec[e][f"finno|{c}|mono{seed}"].astype(float) for c in T}; F = X.lir(m, C["lir"][e]); E = {c: F[c](full[e][c]).astype(np.float32) for c in T}; Me = {c: F[c](m[c]) for c in T}
            for (q, r), v in V.items():
                s = E[q][:250] @ E[r].T; res[f"{q}>{r}|{e} lir|{seed}"] = ranks(s, np.arange(250)); res[f"{q}>{r}|{e} lir+hw|{seed}"] = ranks(s + K * (Me[q] @ Me[r].T).std() / sv[q, r] * v, np.arange(250))
        S.log("pool lir", seed)
    S.save(ROOT / "items/pool-lir.npz", res, {}); S.log("POOL LIR DONE")


if __name__ == "__main__": main()
