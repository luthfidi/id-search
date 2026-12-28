# id-search

[![ci](https://github.com/luthfidi/id-search/actions/workflows/ci.yml/badge.svg)](https://github.com/luthfidi/id-search/actions/workflows/ci.yml) [Bahasa Indonesia](README.id.md) · [Results page](https://luthfidi.github.io/id-search/)

Does search by meaning beat keyword search for Indonesian questions?

On its own it does about as well. Both together do clearly better, because they miss different questions.

I built a chatbot over a news archive that searches by keyword, and I wanted to know what it misses. So I compared the options on [MIRACL](https://huggingface.co/datasets/miracl/miracl), a public set of Indonesian questions where people marked which Wikipedia passages answer them.

| 960 questions, 50,000 passages | A right passage in the top five | nDCG@10 |
|---|---:|---:|
| Postgres' own word search | 76.8% | 0.524 |
| Keywords (BM25) | 88.0% | 0.681 |
| Meaning, a general model | 68.9% | 0.457 |
| Meaning, the same model after I trained it | 76.0% | 0.518 |
| Meaning, a model made for search ([multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)) | 88.5% | 0.667 |
| **Keywords and meaning (e5) together** | **93.2%** | **0.747** |

nDCG@10 is 1 when every right passage is at the top, and drops the further down they are. All scores with their 95% intervals are in [results/scores.json](results/scores.json).

- Together they beat keywords by 5.2 points (95% interval 3.4 to 7.1).
- Meaning alone does not beat keywords. The difference is 0.5 points and could be luck (-1.9 to 2.9).
- Only keywords found a right passage for 68 questions, only meaning for 73. [Look at those questions](https://luthfidi.github.io/id-search/).

## How it works

```mermaid
flowchart LR
  Q["Question"] --> K["BM25<br>rare words count more"]
  Q --> E["e5<br>384 numbers per text"]
  E --> V["pgvector<br>nearest passages"]
  K --> F["Join both lists<br>by position"]
  V --> F
  F --> T["Top five"]
```

The scores of the two lists are on different scales, so only the positions count. A passage earns 1 / (60 + position) from each list, and one that is in both lists rises.

![The search page: one question, with the results for keywords, for meaning and for both](docs/search.png)

## What I would use

For a chatbot over Indonesian text, both together. It adds 30 to 40 ms per question on two CPU cores, and a model of 470 MB. When that is too much, BM25 alone is a good start. It did much better than the word search built into Postgres, whose ranking does not know how rare a word is.

I would not add a general embedding model and expect it to beat keywords. It came last here.

## The 65 misses, read one by one

For 65 questions, both together had no marked passage in the top five. I read those results myself.

| What I found | Questions |
|---|---:|
| The topic is right, but the answer is not there | 35 |
| The answer is there, it is just not marked | 27 |
| The question is unclear | 2 |
| The results are about something else | 1 |

So part of the misses are gaps in the marks. For "Siapa pendiri hotel Hyatt Regency?" (who founded the Hyatt Regency hotels) the top five holds the article on the founder of the Hyatt chain. This is one person's reading ([my notes](results/misses.tsv)), so I left the scores as they are.

## Typed like a chat

The test questions are in formal Indonesian. I retyped 50 of them the way I would send them to a friend ([the list](results/chat.tsv)).

| A right passage in the top five | Formal | Chat |
|---|---:|---:|
| Keywords (BM25) | 94% | 90% |
| Meaning (e5) | 88% | 88% |
| Both together | 96% | 94% |

Fifty questions are too few to be sure: the largest drop is two questions, and it could be luck. The single misses told me more.

"ngo dinh diem" without the Vietnamese accents lost its answer with keywords, because "Ngô" and "ngo" counted as different words. I fixed that by ignoring accents, which took keywords from 88% to 90% here. On the 960 questions it changed no percentage.

Two others are still open. "kapan india merdeka?" (when did India become free) loses its answer with keywords, while the formal question, which asks for the "hari kemerdekaan" (independence day), finds it. "gamki", the short name of a youth movement, loses it with meaning and with both together.

I changed the meaning of two questions by accident, one with a typo and one with a missing word. Without them, chat stands at 92%, 88% and 94%.

## Where I checked myself

- The BM25 here uses no search library, so I compared it with the published one. On the full collection of 1.4 million passages it scores 0.445. The MIRACL paper reports 0.449.
- At first the test leaked into my training. 42 training questions repeated a test question, and another 196 had no answer left once I took out the passages that are answers in the test. Both are gone before training starts.
- e5 may know some answers already. Its makers trained it on MIRACL's training set, and half of the test questions share a right passage with that set. On the 471 that share nothing, both together still win: 90.7% against 86.0%.
- The running service does slightly worse than the table. The table compares a question with every vector. The service asks an index, which is faster and skips some passages: 92.8% for both together.

## What these numbers do not say

- Searching 50,000 passages is easier than searching all 1.4 million. Do not compare these scores with published ones.
- A passage that nobody judged counts as wrong. That is harder on search by meaning: people had judged 53% of its top ten, against 64% for keywords.
- e5 reads the first 128 tokens of a passage, and 39% of the passages are longer. BM25 reads all of it.

## Run it

You need Python 3.12, [uv](https://docs.astral.sh/uv/), Docker, 3 GB of memory, and 3 GB of disk plus the Docker images.

```sh
uv sync
uv run python -m idsearch.download    # questions, passages and two models, 1.1 GB
uv run python -m idsearch.data        # take out the leaks, pick 50,000 passages
uv run python -m idsearch.encode e5   # one vector per passage, about an hour on two CPU cores
docker compose up                     # http://localhost:8000
```

To skip that hour, replace the third and fourth line with the finished files:

```sh
curl -L --output-dir data --remote-name-all https://github.com/luthfidi/id-search/releases/download/data-v1/{passages.jsonl,e5.npy}
```

`GET /search?q=siapa penemu telepon&method=combined&top=5` answers in JSON. `method` is `keyword`, `meaning` or `combined`.

To repeat the test, make the other vectors too, then score everything:

```sh
uv run python -m idsearch.train           # 107 minutes on two CPU cores
uv run python -m idsearch.encode general
uv run python -m idsearch.encode trained
DATABASE_URL=postgresql://postgres:local@localhost/postgres uv run python -m idsearch.evaluate
uv run python -m idsearch.chat_style      # the 50 chat questions, under a minute
uv run pytest                             # also checks that this page shows the measured numbers
```

## The parts

| File | What it does |
|---|---|
| `keyword.py` | BM25, written out so every number can be explained |
| `encode.py` | Turns a text into 384 numbers |
| `database.py` | The passages in Postgres, with a pgvector index |
| `fusion.py` | Joins two result lists by position (reciprocal rank fusion) |
| `api.py` | The search service (FastAPI) |
| `train.py` | Trains the general model on 3,321 questions |
| `evaluate.py`, `metrics.py` | The scores, and whether a difference is more than luck |
| `chat_style.py` | The same test on questions typed like a chat |
| `explorer.py` | The data behind the results page |
| `check_bm25.py` | BM25 on all 1.4 million passages |

## Sources

The code is under the [MIT license](LICENSE). MIRACL and the general model ([paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)) are under Apache 2.0, multilingual-e5-small is under MIT. The passages come from Wikipedia and stay under CC BY-SA, also in `docs/data.json` and in the finished files. The list of filler words comes from Apache Lucene.
