"""Fetch the questions, the human judgments, the passages and two public models from Hugging Face (1.1 GB).

Every source is fixed to one version, so a later change there cannot change the scores here.
"""

from huggingface_hub import snapshot_download

from idsearch.data import DATA

if __name__ == "__main__":
    questions = ["miracl-v1.0-id/*/*-id-train.tsv", "miracl-v1.0-id/*/*-id-dev.tsv"]
    for repo, version, files in (
        ("miracl/miracl", "5be20db9509754dadad47689368639fcec739c00", questions),
        ("miracl/miracl-corpus", "d921ec7e349ce0d28daf30b2da9da5ee698bef0d", "miracl-corpus-v1.0-id/*"),
    ):
        snapshot_download(repo, repo_type="dataset", revision=version, allow_patterns=files, local_dir=DATA)
    files = ["config.json", "model.safetensors", "tokenizer*", "special_tokens_map.json"]
    general = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    for folder, repo, version in (
        ("general", general, "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"),
        ("e5", "intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3"),
    ):
        snapshot_download(repo, revision=version, allow_patterns=files, local_dir=DATA / folder)
