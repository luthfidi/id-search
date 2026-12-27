import random

import torch

from idsearch.train import TEMPERATURE, batch_loss, find_also_right, make_pairs


def test_loss_is_low_when_each_question_matches_its_own_passage():
    vectors = torch.eye(3)
    none = torch.zeros(3, 3, dtype=torch.bool)
    assert batch_loss(vectors, vectors, none) < 0.01
    assert batch_loss(vectors, vectors.roll(1, 0), none) > 1 / TEMPERATURE - 1


def test_a_second_right_passage_is_not_punished():
    questions = torch.eye(2)
    passages = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])  # the third one also answers question 0
    judged = {"q0": {"a": 1, "c": 1}, "q1": {"b": 1, "c": 0}}
    mask = find_also_right([("q0", "a", "x"), ("q1", "b", "c")], ["a", "b", "c"], judged)
    assert mask.tolist() == [[False, False, True], [False, False, False]]
    assert batch_loss(questions, passages, mask) < batch_loss(questions, passages, torch.zeros_like(mask))


def test_pairs_need_a_right_and_a_wrong_passage():
    judged = {"1": {"a": 1, "b": 0}, "2": {"c": 1}, "3": {"d": 0}}
    assert make_pairs(judged, random.Random(0)) == [("1", "a", "b")]
