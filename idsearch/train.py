"""Teach the small model to put a question close to the passages that answer it.

For every question the batch holds one right passage and one that people marked as wrong. The question
must pick its own right passage out of all of them, so the other questions' passages are wrong answers too.
"""

import json
import random

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn.functional import cross_entropy

from idsearch.data import (
    DATA,
    TUNED,
    load_passages,
    passage_text,
    read_judgments,
    read_questions,
    remove_leaks,
    split_validation,
)
from idsearch.encode import embed, embed_all, load_model
from idsearch.metrics import ndcg

EPOCHS, BATCH, LEARNING_RATE, TEMPERATURE = 3, 32, 2e-5, 0.05


def make_pairs(judged, rng):
    """[(question id, right passage, wrong passage)]. A new random choice every epoch."""
    pairs = []
    for question, labels in judged.items():
        right = [p for p, label in labels.items() if label]
        wrong = [p for p, label in labels.items() if not label]
        if right and wrong:
            pairs.append((question, rng.choice(right), rng.choice(wrong)))
    rng.shuffle(pairs)
    return pairs


def batch_loss(questions, passages, also_right):
    """Rows are questions, columns are passages. Question i belongs to passage i.

    also_right marks other passages in the batch that answer the question as well. They are hidden,
    because punishing the model for a correct answer would teach it something wrong.
    """
    scores = questions @ passages.T / TEMPERATURE
    scores = scores.masked_fill(also_right, float("-inf"))
    return cross_entropy(scores, torch.arange(len(questions)))


def find_also_right(batch, passages, judged):
    return torch.tensor(
        [
            [j != i and judged[question].get(p, 0) == 1 for j, p in enumerate(passages)]
            for i, (question, _, _) in enumerate(batch)
        ]
    )


def validation_score(tokenizer, model, judged, questions, texts):
    """Mean nDCG@10 on questions that were held back, searching all of their judged passages."""
    model.eval()
    passages = sorted({p for labels in judged.values() for p in labels})
    ids = sorted(judged)
    p_vectors = embed_all(tokenizer, model, [texts[p] for p in passages])
    q_vectors = embed_all(tokenizer, model, [questions[q] for q in ids])
    scores = []
    for question, row in zip(ids, q_vectors @ p_vectors.T):
        ranked = [passages[i] for i in np.argsort(-row)[:10]]
        scores.append(ndcg(ranked, {p for p, label in judged[question].items() if label}))
    return float(np.mean(scores))


def train(tokenizer, model, judged, validation, questions, texts, epochs=EPOCHS):
    """Returns the validation score before training and after every epoch. Also the weights of the best epoch."""
    rng = random.Random(0)
    torch.manual_seed(0)
    model.embeddings.word_embeddings.weight.requires_grad = (
        False  # 96 of 118 million numbers: too few examples
    )
    trained = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trained, lr=LEARNING_RATE)
    steps = epochs * (len(make_pairs(judged, random.Random(0))) // BATCH)
    warm_up = max(1, steps // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warm_up, max(0.0, (steps - s) / max(1, steps - warm_up)))
    )
    history = [validation_score(tokenizer, model, validation, questions, texts)]
    print("before training", round(history[0], 4), flush=True)
    best = None
    for epoch in range(epochs):
        model.train()
        pairs = make_pairs(judged, rng)
        for start in range(0, len(pairs) - BATCH + 1, BATCH):
            batch = pairs[start : start + BATCH]
            passages = [right for _, right, _ in batch] + [wrong for _, _, wrong in batch]
            q = embed(tokenizer, model, [questions[question] for question, _, _ in batch])
            p = embed(tokenizer, model, [texts[passage] for passage in passages])
            loss = batch_loss(q, p, find_also_right(batch, passages, judged))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trained, 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            if start // BATCH % 10 == 0:
                print(f"epoch {epoch + 1} step {start // BATCH} loss {loss.item():.3f}", flush=True)
        history.append(validation_score(tokenizer, model, validation, questions, texts))
        print(f"after epoch {epoch + 1}", round(history[-1], 4), flush=True)
        if history[-1] == max(history):
            best = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
    return history, best


def load_training_data():
    questions, dev = read_questions("train"), read_questions("dev")
    judged, _ = remove_leaks(questions, read_judgments("train"), dev, read_judgments("dev"))
    judged, validation = split_validation(judged)
    judged, _ = remove_leaks(questions, judged, questions, validation)
    texts = {d["docid"]: passage_text(d) for d in load_passages()}
    return judged, validation, questions, texts


if __name__ == "__main__":
    tokenizer, model = load_model()
    history, best = train(tokenizer, model, *load_training_data())
    if best is None:
        raise SystemExit(f"Training did not help on the validation questions: {history}")
    save_file(best, TUNED)
    TUNED.chmod(0o644)  # save_file makes it private, and the container runs as another user
    (DATA / "training.json").write_text(json.dumps({"validation_ndcg10": history}))
