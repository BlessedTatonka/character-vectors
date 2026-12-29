"""The worked example of the article: one Udmurt query, LaBSE alone against LaBSE with the character vector (seed 17).

python experiments/example.py      writes results/example.json
"""
import json
import numpy as np
import pairs as X
from pairs import ROOT
from static_encoder_lab.character_vectors import CharacterVectors, _features

A, B, N = "udm", "rus_Cyrl", 250
docs = X.documents("finno", 17); mono = X.mono_sentences(docs, 17); vec = np.load(ROOT / "vec/LaBSE.npz")
left, right = [[d[:600] for d in docs[c]] for c in (A, B)]
model = CharacterVectors.fit(left, right); ratio = model.weights / CharacterVectors.fit(left, right, balance=False).weights
T = [X.flores(c, "devtest")[:N] for c in (A, B)]; E = [vec[f"{c}|devtest"][:N] for c in (A, B)]
scale = model.scale(mono[A], mono[B], *[vec[f"finno|{c}|mono17"] for c in (A, B)])
e = E[0] @ E[1].T; v = model.encode(T[0]) @ model.encode(T[1]).T; s = e + scale * v; own = np.arange(N)
i = next(k for k, t in enumerate(T[0]) if "шаттллы" in t); j = int(e[i].argmax()); assert j != i and s[i].argmax() == i
gram = lambda g: float(ratio[__import__("zlib").crc32(g.encode()) % len(ratio)])
out = {"query": T[0][i], "encoder_choice": T[1][j], "translation": T[1][i], "scale": scale,
       "encoder": [float(e[i, j]), float(e[i, i])], "character": [float(v[i, j]), float(v[i, i])], "joint": [float(s[i, j]), float(s[i, i])],
       "w": {g: gram(g) for g in ("шаттл", "шатт", "озьы", "ъёс")}, "queries": N, "right_encoder": int((e.argmax(1) == own).sum()), "right_joint": int((s.argmax(1) == own).sum()),
       "fixed": int(((e.argmax(1) != own) & (s.argmax(1) == own)).sum()), "broken": int(((e.argmax(1) == own) & (s.argmax(1) != own)).sum())}
(ROOT / "example.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n"); print(json.dumps(out, ensure_ascii=False, indent=1))
