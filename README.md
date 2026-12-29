# Character vectors for multilingual sentence encoders

[Русская версия](README.ru.md) · [Weights and results on Hugging Face](https://huggingface.co/BorisTM/character-vectors)

Code for the article **"Adapting multilingual encoders to low-resource languages without fine-tuning or parallel texts"** by Boris T. Malashenko and Valeria A. Efimova.

A multilingual encoder makes many mistakes on languages it was not trained on. We append a character n-gram vector to its sentence vector. The n-gram weights are estimated from ordinary texts in the two languages, so no translations and no training are needed. The encoder stays unchanged, and the joint vectors fit in one ordinary nearest neighbour index.

## Results

Share of queries whose translation is ranked first, %, averaged over LaBSE, BGE-M3, E5-base, E5-small and MiniLM.

| Test | Encoder | + character vector | LIR | LIR + character vector |
|---|---:|---:|---:|---:|
| 15 Finno-Ugric language pairs, FLORES | 78.21 | 86.62 | 81.64 | **87.32** |
| 6 Finno-Ugric languages with Russian, FLORES | 72.43 | 84.84 | 84.61 | **90.30** |
| The same among 100,250 Russian sentences | 45.05 | 68.01 | 69.88 | **80.44** |

LIR is a known method that removes language-specific directions from the encoder vectors.

## Quick start

```bash
pip install numpy huggingface_hub
python download.py            # weights and results, about 90 MB
python examples/shuttle.py    # the search example from the article
python tables.py              # tables 2-4 of the article from the per-query results
```

## Usage

```python
from static_encoder_lab.character_vectors import CharacterVectors

model = CharacterVectors.load("weights/udm-rus_Cyrl.npz")   # a ready language pair
# model = CharacterVectors.fit(articles_a, articles_b)      # or your own: two lists of plain texts

scale = model.scale(sentences_a, sentences_b, encode(sentences_a), encode(sentences_b))
index = model.join(encode(collection), collection, scale)
scores = model.join(encode(queries), queries, scale) @ index.T
```

`encode` is any sentence encoder. `sentences_a` and `sentences_b` are unrelated sentences in the two languages, no labels are needed. [examples/search.py](examples/search.py) is a complete example with LaBSE.

## Contents

- `static_encoder_lab/character_vectors.py`: the method, a module of the Static Encoder Lab library.
- `experiments/`: the experiments. `bash experiments/run.sh` repeats all of them on a CUDA GPU with about 20 GB of disk.
- `tables.py`: recomputes the tables and compares them with the article.
- `tests/`: `python -m pytest tests`.

## Limitations

- Every language pair needs its own weights and its own index.
- The method relies on similar spelling. Unrelated languages in different scripts were not tested.
- Exact n-gram search is still more accurate, but it needs a second index.
- It is not recommended for languages the encoder already knows: accuracy there fell from 99.15 to 99.00 %.

## Citation

```bibtex
@misc{malashenko2026character,
  title  = {Adapting multilingual encoders to low-resource languages without fine-tuning or parallel texts},
  author = {Malashenko, Boris T. and Efimova, Valeria A.},
  year   = {2026},
  url    = {https://github.com/BlessedTatonka/character-vectors}
}
```

The code is released under the [MIT license](LICENSE). The weights and results are released under CC BY-SA 4.0.
