import math

import numpy as np
import pytest

from idsearch.data import no_overlap, normalise, remove_leaks, split_validation
from idsearch.explorer import group
from idsearch.fusion import combine
from idsearch.keyword import BM25, split_words
from idsearch.metrics import difference, hit, ndcg


def test_ndcg_by_hand():
    # Relevant passages at positions 1 and 3, out of two that exist.
    assert ndcg(["a", "x", "b"], {"a", "b"}) == pytest.approx((1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3)))
    assert ndcg(["a", "b"], {"a", "b"}) == 1
    assert ndcg(["x"], {"a"}) == 0


def test_ndcg_ignores_everything_after_k():
    assert ndcg(["x"] * 10 + ["a"], {"a"}, k=10) == 0


def test_hit_counts_only_the_first_k():
    assert hit(["x", "a"], {"a"}, k=2) == 1
    assert hit(["x", "a"], {"a"}, k=1) == 0


def test_difference_tells_a_real_gap_from_noise():
    noise = np.random.default_rng(1).normal(0, 0.2, 500)
    mean, low, high = difference(0.5 + noise, np.full(500, 0.4))
    assert low < mean < high and low > 0
    _, low, high = difference(noise, np.zeros(500))
    assert low < 0 < high


def test_bm25_prefers_rare_words_and_short_passages():
    search = BM25(["ibu kota Peru adalah Lima", "kota tua di Jakarta", "kota " + "panjang " * 40, "gunung"])
    assert [row for row, _ in search.search("kota Peru")] == [0, 1, 2]


def test_bm25_matches_word_forms():
    search = BM25(["cara pembayaran tiket", "jadwal kereta"])
    assert [row for row, _ in search.search("membayar")] == [0]


def test_accents_do_not_matter():
    assert split_words("Ngô Đình Diệm") == split_words("ngo dinh diem") == ["ngo", "dinh", "diem"]


def test_filler_words_do_not_count():
    assert split_words("Siapakah yang akan membeli bola lampu?") == ["beli", "bola", "lampu"]


def test_bm25_without_a_shared_word_finds_nothing():
    assert BM25(["satu", "dua"]).search("tiga") == []


def test_fusion_rewards_passages_found_by_both():
    both = combine([("a", 9.0), ("b", 8.0)], [("c", 0.9), ("b", 0.8)])
    assert both[0][0] == "b"
    assert both[0][1] == pytest.approx(2 / 62)


def test_leaks_are_removed():
    questions = {"1": "Dimana Monas?", "2": "Siapa Kartini?", "3": "Apa itu DNA?"}
    train = {"1": {"p1": 1}, "2": {"p2": 1, "p3": 0}, "3": {"p4": 1, "p5": 1}}
    clean, dropped = remove_leaks(questions, train, {"9": "dimana monas"}, {"9": {"p2": 1, "p4": 1}})
    # 1 is the same question, 2 loses its only answer, 3 keeps the answer that dev does not use.
    assert clean == {"3": {"p5": 1}}
    assert dropped == {"same_question": 1, "no_answer_left": 1, "labels": 2}


def test_no_overlap_drops_questions_that_share_text_or_a_right_passage_with_train():
    questions = {"same text": "Siapa Kartini?", "same answer": "b", "only a wrong passage": "c", "new": "d"}
    judged = {
        "same text": {"p1": 1},
        "same answer": {"p2": 1, "p3": 0},
        "only a wrong passage": {"p4": 1, "p5": 0},
        "new": {"p6": 1},
    }
    train = {"t1": {"p9": 1}, "t2": {"p2": 1, "p4": 0, "p5": 1}}
    left = no_overlap(questions, judged, {"t1": "siapa kartini", "t2": "lain"}, train)
    assert left == ["only a wrong passage", "new"]


def test_validation_questions_leave_training():
    judged = {str(i): {"p": 1} for i in range(10)}
    train, validation = split_validation(judged, size=3)
    assert len(validation) == 3 and not set(train) & set(validation) and len(train) == 7


def test_normalise_ignores_case_and_punctuation():
    assert normalise("Dimana  Monas ?") == normalise("dimana monas")


def test_explorer_groups():
    assert [group(1, 1), group(1, 0), group(0, 1), group(0, 0)] == [None, "keyword", "meaning", "neither"]
