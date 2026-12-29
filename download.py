"""Downloads the weights and the per-query results into weights/ and results/."""
from pathlib import Path
from huggingface_hub import snapshot_download

snapshot_download("BorisTM/character-vectors", allow_patterns=["weights/*", "results/*"], local_dir=Path(__file__).resolve().parent)
