"""Turn text into 384 numbers, so that texts with the same meaning end up close to each other."""

import sys

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

from idsearch.data import DATA, load_passages, passage_text

MAX_TOKENS = 128
# folder, numbers that training changed, text in front of a question, text in front of a passage
MODELS = {
    "general": ("general", None, "", ""),
    "trained": ("general", "trained.safetensors", "", ""),
    "e5": ("e5", None, "query: ", "passage: "),  # its makers trained it with these words in front
}


class Encoder:
    def __init__(self, name):
        folder, changed, self.before_question, self.before_passage = MODELS[name]
        self.tokenizer = AutoTokenizer.from_pretrained(DATA / folder)
        self.model = AutoModel.from_pretrained(DATA / folder).eval()
        if changed:
            # Only the trained layers are in the file, so names may be missing. Unknown names mean a wrong file.
            loaded = self.model.load_state_dict(load_file(DATA / changed), strict=False)
            if loaded.unexpected_keys:
                raise RuntimeError(f"{changed} does not fit this model: {loaded.unexpected_keys[:3]}")

    def embed(self, texts):
        """One row per text: run the model, average the word vectors, scale to length 1."""
        batch = self.tokenizer(
            texts, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt"
        )
        words = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        average = (words * mask).sum(1) / mask.sum(1)
        return torch.nn.functional.normalize(average, dim=1)

    def embed_all(self, texts, batch_size=64):
        """Many texts, without training. Similar lengths go together, so little time is lost on padding."""
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = torch.zeros(len(texts), self.model.config.hidden_size)
        with torch.inference_mode():
            for start in range(0, len(order), batch_size):
                rows = order[start : start + batch_size]
                vectors[rows] = self.embed([texts[i] for i in rows])
        return vectors.numpy()

    def questions(self, texts):
        return self.embed_all([self.before_question + text for text in texts])

    def passages(self, texts):
        return self.embed_all([self.before_passage + text for text in texts])


if __name__ == "__main__":
    name = sys.argv[1]
    texts = [passage_text(p) for p in load_passages()]
    np.save(DATA / f"{name}.npy", Encoder(name).passages(texts).astype(np.float16))
