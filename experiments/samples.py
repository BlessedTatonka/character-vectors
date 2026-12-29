"""FinugorBib and Tatoeba samples rebuilt from public files by the identifiers in samples.json.

FinugorBib is read at a fixed revision. Tatoeba replaces its exports every week, so a sentence edited or
deleted there later cannot be restored; the checksum of every column shows whether the texts are the same.

python experiments/samples.py      downloads the sources and checks all samples
"""
import bz2, hashlib, json
from pathlib import Path
import common as S

BIB = "https://huggingface.co/datasets/slone/finugorbib/resolve/8dd9964320cc93d452d1490b1173ccffba927f10/data/subset=all_to_rus/split=test/ed03deaecd0c4427ae6a0f9cff511ba6-0.parquet"
TATOEBA = "https://downloads.tatoeba.org/exports/per_language/{0}/{0}_sentences.tsv.bz2"
LIST = json.loads((S.HERE / "samples.json").read_text()); MIN, MAX = 4, 72  # words in a verse


def words(text):
    import re, unicodedata
    return len(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def verses(path):
    import pyarrow.parquet as pq
    cells = {}
    for r in pq.read_table(path).to_pylist():
        if r["book_chapter_verse"] and r["other_lang"] == "rus":
            for c, t in ((r["lang_code"], r["text"]), ("rus", r["other"])):
                if t and MIN <= words(t) <= MAX: cells.setdefault((r["book_chapter_verse"], c), set()).add(t)
    return {k: next(iter(v)) for k, v in cells.items() if len(v) == 1}


def sentences(path):
    with bz2.open(path, "rt", encoding="utf-8") as f: return {int(i): t for i, _, t in (line.rstrip("\n").split("\t", 2) for line in f)}


def panels(root):
    cache = root / "inputs/samples.json"
    if cache.exists(): return json.loads(cache.read_text())
    bible = verses(S.download(BIB, root / "inputs/finugorbib-test.parquet")); tato = {c: sentences(S.download(TATOEBA.format(c), root / "inputs" / f"tatoeba-{c}.tsv.bz2")) for c in ("udm", "mhr", "rus")}; out = {}
    for k, p in LIST.items():
        if k == "flores_articles": continue
        texts = {}
        for n, c in enumerate(p["sha256"]): texts[c] = [tato[c][int(i.split("-")[n])] for i in p["ids"]] if k.startswith(("tt_", "new_")) else [bible[i, c] for i in p["ids"]]
        for c, t in texts.items():
            if hashlib.sha256(json.dumps(t, ensure_ascii=False).encode()).hexdigest() != p["sha256"][c]: raise RuntimeError(f"{k}, {c}: the texts differ from the ones used in the article")
        out[k] = dict(texts=texts, pairs=p["pairs"], groups=p["groups"])
    cache.write_text(json.dumps(out, ensure_ascii=False)); return out


if __name__ == "__main__": print({k: len(p["groups"]) for k, p in panels(S.HERE.parent / "results").items()}, "samples are identical")
