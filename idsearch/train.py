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
    load_passages,
    passage_text,
    read_judgments,
    read_questions,
    remove_leaks,
    split_validation,
)
from idsearch.encode import Encoder
from idsearch.metrics import ndcg

EPOCHS, BATCH, LEARNING_RATE, TEMPERATURE = 3, 32, 2e-5, 0.05
FROZEN_LAYERS = 6  # of 12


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


def validation_score(encoder, judged, questions, texts):
    """Mean nDCG@10 on questions that were held back, searching all of their judged passages."""
    encoder.model.eval()
    passages = sorted({p for labels in judged.values() for p in labels})
    ids = sorted(judged)
    p_vectors = encoder.passages([texts[p] for p in passages])
    q_vectors = encoder.questions([questions[q] for q in ids])
    scores = []
    for question, row in zip(ids, q_vectors @ p_vectors.T):
        ranked = [passages[i] for i in np.argsort(-row)[:10]]
        scores.append(ndcg(ranked, {p for p, label in judged[question].items() if label}))
    return float(np.mean(scores))


def train(encoder, judged, validation, questions, texts, epochs=EPOCHS):
    """Returns the validation score before training and after every epoch. Also the weights of the best epoch."""
    rng = random.Random(0)
    torch.manual_seed(0)
    model = encoder.model
    # Only the upper layers learn. The word table is 96 of the 118 million numbers, and we have too few
    # examples to change it well. Leaving the lower layers alone makes a step much cheaper.
    model.requires_grad_(False)
    model.encoder.layer[FROZEN_LAYERS:].requires_grad_(True)
    # Work out each layer again on the way back, and keep only its input. That costs time and saves memory.
    model.gradient_checkpointing_enable({"use_reentrant": False})
    trained = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trained, lr=LEARNING_RATE)
    steps = epochs * (len(make_pairs(judged, random.Random(0))) // BATCH)
    warm_up = max(1, steps // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warm_up, max(0.0, (steps - s) / max(1, steps - warm_up)))
    )
    history = [validation_score(encoder, validation, questions, texts)]
    print("before training", round(history[0], 4), flush=True)
    best = None
    for epoch in range(epochs):
        model.train()
        pairs = make_pairs(judged, rng)
        for start in range(0, len(pairs) - BATCH + 1, BATCH):
            batch = pairs[start : start + BATCH]
            asked, right, wrong = zip(*batch)
            q = encoder.embed([questions[question] for question in asked])
            p = torch.cat([encoder.embed([texts[passage] for passage in half]) for half in (right, wrong)])
            loss = batch_loss(q, p, find_also_right(batch, right + wrong, judged))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trained, 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            if start // BATCH % 10 == 0:
                print(f"epoch {epoch + 1} step {start // BATCH} loss {loss.item():.3f}", flush=True)
        history.append(validation_score(encoder, validation, questions, texts))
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
    history, best = train(Encoder("general"), *load_training_data())
    (DATA / "training.json").write_text(json.dumps({"validation_ndcg10": history}))
    if best is None:
        raise SystemExit(f"Training did not help on the validation questions: {history}")
    save_file(best, DATA / "trained.safetensors")
    (DATA / "trained.safetensors").chmod(0o644)  # save_file makes it private to one user
