"""Search with LaBSE and the stored weights: one index of joined vectors. Downloads LaBSE (1.8 GB) on the first run.

python examples/search.py [CACHE_FOLDER]
"""
import json, sys
from pathlib import Path
import numpy as np, torch
from transformers import AutoModel, AutoTokenizer
HERE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(HERE))
from static_encoder_lab.character_vectors import CharacterVectors

PAIR = "udm-rus_Cyrl"; NAME = "sentence-transformers/LaBSE"; cache = sys.argv[1] if len(sys.argv) > 1 else None
tokenizer, encoder = AutoTokenizer.from_pretrained(NAME, cache_dir=cache), AutoModel.from_pretrained(NAME, cache_dir=cache).eval()


def encode(texts):
    with torch.inference_mode(): return encoder(**tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")).pooler_output.numpy()


x = json.loads((HERE / "results/example.json").read_text()); queries, collection = [x["query"]], [x["encoder_choice"], x["translation"]]
model = CharacterVectors.load(HERE / f"weights/{PAIR}.npz"); scale = json.loads((HERE / "weights/scales.json").read_text())[PAIR]["LaBSE"]["encoder"]
index = model.join(encode(collection), collection, scale)          # 768 + 1024 coordinates, any inner-product index
scores = model.join(encode(queries), queries, scale) @ index.T
for s, i in sorted(((float(s), i) for i, s in enumerate(scores[0])), reverse=True): print(f"{s:.3f}  {collection[i].strip()}")
assert np.allclose(scores[0], x["joint"], atol=2e-3)
