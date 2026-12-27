"""Fetch the questions, the human judgments, the passages and the public model from Hugging Face (650 MB)."""

from huggingface_hub import snapshot_download

from idsearch.data import DATA, MODEL

if __name__ == "__main__":
    questions = ["miracl-v1.0-id/*/*-id-train.tsv", "miracl-v1.0-id/*/*-id-dev.tsv"]
    snapshot_download("miracl/miracl", repo_type="dataset", allow_patterns=questions, local_dir=DATA)
    passages = "miracl-corpus-v1.0-id/*"
    snapshot_download("miracl/miracl-corpus", repo_type="dataset", allow_patterns=passages, local_dir=DATA)
    snapshot_download(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        allow_patterns=["config.json", "model.safetensors", "tokenizer*", "special_tokens_map.json"],
        local_dir=MODEL,
    )
