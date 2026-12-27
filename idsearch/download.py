"""Fetch the questions, the human judgments, the passages and two public models from Hugging Face (1.1 GB)."""

from huggingface_hub import snapshot_download

from idsearch.data import DATA

if __name__ == "__main__":
    questions = ["miracl-v1.0-id/*/*-id-train.tsv", "miracl-v1.0-id/*/*-id-dev.tsv"]
    snapshot_download("miracl/miracl", repo_type="dataset", allow_patterns=questions, local_dir=DATA)
    passages = "miracl-corpus-v1.0-id/*"
    snapshot_download("miracl/miracl-corpus", repo_type="dataset", allow_patterns=passages, local_dir=DATA)
    model = ["config.json", "model.safetensors", "tokenizer*", "special_tokens_map.json"]
    for folder, repo in (
        ("general", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
        ("e5", "intfloat/multilingual-e5-small"),
    ):
        snapshot_download(repo, allow_patterns=model, local_dir=DATA / folder)
