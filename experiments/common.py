"""Shared arithmetic, data loading and scoring."""
import hashlib, json, os, re, sys, tarfile, time
from pathlib import Path
from urllib.request import Request, urlopen
import numpy as np
from scipy.sparse import csr_matrix, diags

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
PLAN = {'vocab': 16384, 'dimension': 1024, 'max_tokens': 128, 'min_words': 60, 'max_docs': 3000, 'sif_a': 0.001, 'csls_k': 4, 'bootstrap': {'resamples': 5000, 'seed': 4721}}
FLORES = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
WIKI_REV = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
WIKI = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/" + WIKI_REV
WIKI_TREE = "https://huggingface.co/api/datasets/wikimedia/wikipedia/tree/" + WIKI_REV
SMUGRI = "https://huggingface.co/datasets/tartuNLP/smugri-flores-testset/resolve/7daaebc363c81a31192a7ea62efc36fb6df7ec2f"
_GRAM_WIDTHS, _GRAM_PERSON = (3, 4, 5), b"cultura-char-v1"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def canonical(text):
    import unicodedata
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def pair_weight(a, b):
    a, b = a.astype(float) + 1, b.astype(float) + 1
    a, b = a / a.sum(), b / b.sum()
    return 2 * np.sqrt(a * b) / (a + b)


def bag(ids, size):
    n = np.array([len(x) for x in ids], dtype=np.int64)
    flat = np.fromiter((i for x in ids for i in x), dtype=np.int64, count=int(n.sum()))
    m = csr_matrix((np.ones(len(flat)), flat, np.r_[0, n.cumsum()]), shape=(len(ids), size))
    m.sum_duplicates()
    return m


def dense_sim(x, y, table):
    out = []
    for m in (x, y):
        v = np.asarray(m @ table)
        norm = np.linalg.norm(v, axis=1, keepdims=True)
        out.append((v / np.where(norm > 0, norm, 1)).astype(np.float32).astype(float))
    return out[0] @ out[1].T


def sparse_sim(x, y, weight):
    out = []
    for m in (x, y):
        m = (m @ diags(weight)).tocsr()
        norm = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel())
        out.append(diags(1 / np.where(norm > 0, norm, 1)) @ m)
    return np.asarray((out[0] @ out[1].T).todense())


def csls(s, k):
    r = np.partition(s, -k, axis=1)[:, -k:].mean(axis=1, keepdims=True)
    c = np.partition(s, -k, axis=0)[-k:].mean(axis=0, keepdims=True)
    return 2 * s - r - c


def credit(s):
    """Top-one credit, both directions, 1/k for k tied leaders. Shape [2, n]."""
    s, rows = np.asarray(s).round(12), []
    for x in (s, s.T):
        truth = np.diag(x)[:, None]
        rows.append(np.where((x > truth).any(axis=1), 0.0, 1 / (x == truth).sum(axis=1)))
    return np.array(rows)


def idf(df, n):
    return np.log((n + 1) / (df + 1)) + 1


def bootstrap(d, groups):
    """d: [..., n] paired differences. Resample groups of rows, everything else kept together."""
    cfg = PLAN["bootstrap"]
    v = d.reshape(-1, d.shape[-1]).mean(axis=0)
    _, g = np.unique(np.asarray(groups), return_inverse=True)
    total, size = np.bincount(g, v), np.bincount(g)
    pick = np.random.default_rng(cfg["seed"]).integers(0, len(size), (cfg["resamples"], len(size)))
    b = total[pick].sum(axis=1) / size[pick].sum(axis=1)
    return [float(100 * v.mean()), *(100 * np.percentile(b, [2.5, 97.5])).tolist()]


def download(url, path):
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    log("download", url)
    with urlopen(Request(url, headers={"User-Agent": "research-code"}), timeout=120) as r, tmp.open("wb") as f:
        while block := r.read(1 << 20):
            f.write(block)
    tmp.rename(path)
    return path


def lines(path):
    return path.read_text(encoding="utf-8-sig").splitlines()


def flores(root, code, split):
    return lines(root / "inputs/flores" / f"{code}.{split}")


def documents(root, flores_code, wiki, seed, limit):
    """Hash-ranked eligible articles of the first shard, exact test sentences excluded, 90% drawn per seed."""
    import pyarrow.parquet as pq
    cache = root / "inputs/wiki" / f"{wiki}.selected.json"
    if cache.exists():
        docs = json.loads(cache.read_text(encoding="utf-8"))
    else:
        found = []
        for batch in pq.ParquetFile(root / "inputs/wiki" / f"{wiki}.parquet").iter_batches(columns=["id", "text"], batch_size=512):
            for row in batch.to_pylist():
                if len(row["text"].split()) >= PLAN["min_words"]:
                    found.append((hashlib.sha256(f"{wiki}:{row['id']}".encode()).hexdigest(), row["text"].strip()))
        found.sort()
        docs = [t for _, t in found[:PLAN["max_docs"] * 10 // 9 + 1]]
        tests = {canonical(t) for s in ("dev", "devtest") for t in flores(root, flores_code, s)}
        docs = [d for d in docs if not any(canonical(p) in tests for p in re.split(r"[\r\n]+|(?<=[.!?…])\s+", d))]
        tmp = cache.with_name(f"{cache.name}.{os.getpid()}")  # two lanes may build the same cache
        tmp.write_text(json.dumps(docs, ensure_ascii=False), encoding="utf-8")
        tmp.rename(cache)
    order = np.random.default_rng([seed, int(hashlib.sha256(wiki.encode()).hexdigest()[:8], 16)]).permutation(len(docs))
    return [docs[i] for i in order[:min(limit, max(1, len(docs) * 9 // 10))]]


def fetch(root, groups):
    """FLORES-200, FLORES-250 for the Finno-Ugric languages and the first Wikipedia shard of every language."""
    data = root / "inputs"; wiki = {f: w for g in groups.values() for f, w in g.items()}; big = [c for c in wiki if "_" in c]; small = [c for c in wiki if "_" not in c]
    (data / "flores").mkdir(parents=True, exist_ok=True); (data / "wiki").mkdir(exist_ok=True)
    want = {f"flores200_dataset/{s}/{c}.{s}": f"{c}.{s}" for s in ("dev", "devtest") for c in big}
    if any(not (data / "flores" / n).exists() for n in want.values()):
        with tarfile.open(download(FLORES, data / "flores200_dataset.tar.gz")) as t:
            for m in t:
                name = want.get(m.name.removeprefix("./"))
                if name: (data / "flores" / name).write_bytes(t.extractfile(m).read())
    for c in small:
        (data / "flores" / f"{c}.devtest").write_bytes(download(f"{SMUGRI}/flores250.{c}", data / f"flores250.{c}").read_bytes()); (data / "flores" / f"{c}.dev").write_text("")
    for w in sorted(set(wiki.values())):
        tree = json.loads(download(f"{WIKI_TREE}/20231101.{w}", data / "wiki" / f"{w}.json").read_text())
        x = min((x for x in tree if x["path"].endswith(".parquet")), key=lambda x: x["path"]); p = download(f"{WIKI}/{x['path']}", data / "wiki" / f"{w}.parquet")
        with p.open("rb") as f: assert hashlib.file_digest(f, "sha256").hexdigest() == x["lfs"]["oid"], p
    log("FETCHED")


def article_urls(root, split):
    """Number of the source article of every FLORES devtest sentence."""
    return json.loads((HERE / "samples.json").read_text())["flores_articles"]


def train_tokenizer(texts, *, algorithm="bpe", vocab_size=8000, min_frequency=2, lowercase=True):
    """Fit a tokenizer on caller-provided training documents. UNK is a real row."""
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
    if vocab_size < 2 or min_frequency < 1:
        raise ValueError("vocab_size >= 2 and min_frequency >= 1 required")
    unk = "[UNK]"
    if algorithm == "bpe":
        model = models.BPE(unk_token=unk)
        trainer = trainers.BpeTrainer(vocab_size=vocab_size,min_frequency=min_frequency,special_tokens=[unk],show_progress=False)
    elif algorithm == "wordpiece":
        model = models.WordPiece(unk_token=unk)
        trainer = trainers.WordPieceTrainer(vocab_size=vocab_size,min_frequency=min_frequency,special_tokens=[unk],show_progress=False)
    elif algorithm == "unigram":
        model = models.Unigram()
        trainer = trainers.UnigramTrainer(vocab_size=vocab_size,unk_token=unk,special_tokens=[unk],show_progress=False)
    elif algorithm == "word":
        model = models.WordLevel(unk_token=unk)
        trainer = trainers.WordLevelTrainer(vocab_size=vocab_size,min_frequency=min_frequency,special_tokens=[unk],show_progress=False)
    else:
        raise ValueError(f"unknown vocabulary algorithm {algorithm!r}")
    tok = Tokenizer(model)
    norm = [normalizers.NFKC()]
    if lowercase:
        norm.append(normalizers.Lowercase())
    tok.normalizer = normalizers.Sequence(norm)
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    if algorithm == "wordpiece":
        tok.decoder = decoders.WordPiece()
    tok.train_from_iterator(texts, trainer=trainer)
    if tok.get_vocab_size() < 2:
        raise ValueError("training texts yielded no usable vocabulary")
    return tok


def _special_ids(tokenizer) -> set[int]:
    """Special and unknown IDs exactly as the frozen study identified them."""
    definition = json.loads(tokenizer.to_str())
    special = {int(row["id"]) for row in definition.get("added_tokens", []) if row.get("special")}
    unknown = definition.get("model", {}).get("unk_token")
    if unknown is not None:
        token_id = tokenizer.token_to_id(unknown) if hasattr(tokenizer, "token_to_id") else None
        if token_id is not None:
            special.add(token_id)
    unknown_id = definition.get("model", {}).get("unk_id")
    if isinstance(unknown_id, int) and not isinstance(unknown_id, bool):
        special.add(unknown_id)
    return special


def _median_normalize(values: np.ndarray) -> float:
    """Scale by the shared median positive row norm; keep zero rows exactly zero."""
    norms = np.linalg.norm(values, axis=1)
    positive = norms > 1e-10
    if values.dtype != np.float32 or not np.isfinite(values).all() or not positive.any():
        raise ValueError("a finite float32 initializer with positive rows is required")
    median = float(np.median(norms[positive]))
    values /= median
    return median


def character_hash_rows(tokenizer, dimension: int):
    """Sum signed BLAKE2b features for boundary-marked Unicode 3/4/5-grams.

    Rows follow the tokenizer's own ID order over its whole vocabulary; special
    and unknown IDs stay exactly zero. Counts are the actual per-row n-gram
    occurrence totals, never corpus frequencies.
    """
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
        raise ValueError("dimension must be a positive integer")
    vocabulary = tokenizer.get_vocab_size()
    special = _special_ids(tokenizer)
    table = np.zeros((vocabulary, dimension), np.float32)
    counts = np.zeros(vocabulary, np.int64)
    for row in range(vocabulary):
        if row in special:
            continue
        surface = tokenizer.id_to_token(row)
        if not isinstance(surface, str):
            raise ValueError(f"tokenizer does not define contiguous lexical row {row}")
        if surface is None:
            continue
        if surface.startswith("##"):
            surface = surface[2:]
        if not surface:
            continue
        marked = "<" + surface + ">"
        grams = 0
        for width in _GRAM_WIDTHS:
            for start in range(max(0, len(marked) - width + 1)):
                gram = marked[start:start + width]
                digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=16, person=_GRAM_PERSON).digest()
                column = int.from_bytes(digest[:8], "little") % dimension
                table[row, column] += 1 if digest[8] & 1 == 0 else -1
                grams += 1
        counts[row] = grams
    _median_normalize(table)
    return table


class Lexicon:
    """Shared BPE vocabulary, character directions, and unpaired per-language statistics."""

    def __init__(self, docs, tokenizer=None, directions=None):
        if tokenizer is None:
            tokenizer = train_tokenizer([t for d in docs.values() for t in d], vocab_size=PLAN["vocab"])
            directions = character_hash_rows(tokenizer, PLAN["dimension"])
        self.tok = tokenizer
        size = tokenizer.get_vocab_size()
        full = {c: bag(self.ids(d), size) for c, d in docs.items()}
        joint = sum(np.asarray(m.sum(axis=0)).ravel() for m in full.values())
        head = {c: bag([r[:PLAN["max_tokens"]] for r in self.ids(d)], size) for c, d in docs.items()}
        self.freq = {c: np.asarray(m.sum(axis=0)).ravel() for c, m in head.items()}
        self.df = {c: np.asarray(m.getnnz(axis=0)).ravel() for c, m in head.items()}
        self.n = {c: m.shape[0] for c, m in head.items()}
        norm = np.linalg.norm(directions.astype(float), axis=1)
        self.valid = norm > 0
        self.unit = directions / np.where(self.valid, norm, 1)[:, None]
        self.base = (1 + joint) ** -0.25
        self.size = size

    def ids(self, texts):
        return [e.ids for e in self.tok.encode_batch(texts, add_special_tokens=False)]

    def bags(self, texts):
        return bag([r[:PLAN["max_tokens"]] for r in self.ids(texts)], self.size)

    def weights(self, a, b):
        w = pair_weight(self.freq[a], self.freq[b])
        f = self.freq[a] + self.freq[b]
        s = PLAN["sif_a"] / (PLAN["sif_a"] + f / f.sum())
        i = idf(self.df[a] + self.df[b], self.n[a] + self.n[b])
        return w, {"none": np.ones(self.size), "base": self.base, "idf": i, "sif": s}

    def table(self, weight):
        return (self.unit * weight[:, None]).astype(np.float16).astype(float)


def save(path, arrays, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part.npz")
    np.savez_compressed(tmp, meta=json.dumps(meta, ensure_ascii=False), **arrays)
    tmp.rename(path)
