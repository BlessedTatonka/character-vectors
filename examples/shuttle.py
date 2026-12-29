"""The worked example of the article with the stored Udmurt-Russian weights. Needs numpy only, no model is loaded.

The two LaBSE similarities are read from results/example.json. examples/search.py computes them with the model.
"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(HERE))
from static_encoder_lab.character_vectors import CharacterVectors

x = json.loads((HERE / "results/example.json").read_text()); scale = json.loads((HERE / "weights/scales.json").read_text())["udm-rus_Cyrl"]["LaBSE"]["encoder"]
model = CharacterVectors.load(HERE / "weights/udm-rus_Cyrl.npz")
character = (model.encode([x["query"]]) @ model.encode([x["encoder_choice"], x["translation"]]).T)[0]; joint = np.array(x["encoder"]) + scale * character
print("Запрос:", x["query"].strip()); print(f"Масштаб символьного вектора: {scale:.3f}\n")
for i, k in enumerate(("encoder_choice", "translation")): print(f"LaBSE {x['encoder'][i]:.4f}  символьный вектор {character[i]:.4f}  сумма {joint[i]:.4f}  {x[k].strip()}")
assert np.allclose(joint, x["joint"], atol=5e-4) and joint[1] > joint[0]; print("\nПеревод занял первое место, числа совпали с примером в статье.")
