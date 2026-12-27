"""The database and the service, on a real Postgres with a stand-in for the model."""

import numpy as np
import pgserver
import psycopg
import pytest
from fastapi.testclient import TestClient

from idsearch import api, database
from idsearch.data import passage_text

PASSAGES = [
    {"docid": "1#0", "title": "Lima", "text": "Lima adalah ibu kota Peru."},
    {"docid": "2#0", "title": "Dompet digital", "text": "Cara membayar tiket dengan ponsel."},
    {"docid": "3#0", "title": "Gunung Semeru", "text": "Gunung tertinggi di Pulau Jawa."},
]


class FakeEncoder:
    """One direction per topic, so the nearest passage is known in advance."""

    def questions(self, texts):
        return np.array([self.vector(text) for text in texts])

    passages = questions

    def vector(self, text):
        vector = np.full(384, 0.01, dtype=np.float32)
        for direction, words in enumerate((["peru", "lima"], ["bayar", "transfer"], ["gunung", "puncak"])):
            vector[direction] += any(word in text.lower() for word in words)
        return vector / np.linalg.norm(vector)


class OtherEncoder(FakeEncoder):
    def vector(self, text):
        return np.roll(super().vector(text), 5)


@pytest.fixture(scope="module")
def url(tmp_path_factory):
    server = pgserver.get_server(tmp_path_factory.mktemp("pg"))
    with psycopg.connect(server.get_uri(), autocommit=True) as connection:
        vectors = FakeEncoder().passages([passage_text(p) for p in PASSAGES])
        database.load(connection, PASSAGES, vectors)
    yield server.get_uri()
    server.cleanup()


@pytest.fixture(scope="module")
def client(url):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("DATABASE_URL", url)
        patch.setattr(api, "load_encoder", FakeEncoder)
        with TestClient(api.app) as client:
            yield client


def test_word_search_matches_word_forms(url):
    with psycopg.connect(url) as connection:
        assert [id for id, _ in database.word_search(connection, "pembayaran tiket?")] == ["2#0"]


def test_word_search_survives_signs_and_empty_questions(url):
    with psycopg.connect(url) as connection:
        assert database.word_search(connection, "Peru & | ! ( ' :* \\")[0][0] == "1#0"
        assert database.word_search(connection, "?!") == []


def test_meaning_finds_what_words_miss(client):
    question = {"q": "puncak mana paling menjulang", "top": 1}
    keyword = client.get("/search", params=question | {"method": "keyword"}).json()["results"]
    meaning = client.get("/search", params=question | {"method": "meaning"}).json()["results"]
    assert keyword == []
    assert [r["id"] for r in meaning] == ["3#0"]


def test_combined_is_the_default_and_returns_the_passage(client):
    answer = client.get("/search", params={"q": "ibu kota Peru", "top": 2}).json()
    assert answer["method"] == "combined"
    assert len(answer["results"]) == 2
    assert answer["results"][0] | {"score": 0} == {
        "id": "1#0", "title": "Lima", "text": "Lima adalah ibu kota Peru.", "score": 0,
    }  # fmt: skip


@pytest.mark.parametrize(
    "bad", [{"q": ""}, {"q": "x" * 301}, {"q": "a", "method": "ids"}, {"q": "a", "top": 0}, {}]
)
def test_bad_requests_are_refused(client, bad):
    assert client.get("/search", params=bad).status_code == 422


def test_vectors_from_another_model_are_refused(url, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setattr(api, "load_encoder", OtherEncoder)
    with pytest.raises(RuntimeError, match="another model"), TestClient(api.app):
        pass


def test_page_loads(client):
    assert "Ask in Indonesian" in client.get("/").text
