"""Turn text into vectors: run the model, average the word vectors, scale to length 1."""

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

from idsearch.data import DATA, MODEL, TUNED, load_passages, passage_text

MAX_TOKENS = 128


def load_model(tuned=False):
    """The public model. With tuned=True, the numbers that training changed are put on top."""
    tokenizer, model = AutoTokenizer.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL)
    if tuned:
        model.load_state_dict(load_file(TUNED), strict=False)
    return tokenizer, model.eval()


def embed(tokenizer, model, texts):
    """One row per text. Keeps gradients, so training uses the same function as search."""
    batch = tokenizer(texts, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
    words = model(**batch).last_hidden_state
    mask = batch["attention_mask"].unsqueeze(-1)
    average = (words * mask).sum(1) / mask.sum(1)
    return torch.nn.functional.normalize(average, dim=1)


def embed_all(tokenizer, model, texts, batch_size=64):
    """Many texts without gradients. Similar lengths go together, so little time is lost on padding."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    vectors = torch.zeros(len(texts), model.config.hidden_size)
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            vectors[rows] = embed(tokenizer, model, [texts[i] for i in rows])
    return vectors.numpy()


if __name__ == "__main__":
    texts = [passage_text(p) for p in load_passages()]
    for tuned, name in ((False, "base.npy"), (True, "tuned.npy")):
        if tuned and not TUNED.exists():
            continue
        np.save(DATA / name, embed_all(*load_model(tuned), texts).astype(np.float16))
