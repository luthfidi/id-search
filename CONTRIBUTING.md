# Contributing

Issues are welcome in English or Indonesian. The most useful ones:

- a number in the README that you cannot repeat (say which command you ran and what you got)
- a note in [results/misses.tsv](results/misses.tsv) that you read differently
- a question that search gets wrong for a reason the README does not mention

For a code change, open an issue first when it is more than a small fix. Then run what CI runs:

```sh
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

These need no downloads. When a change can move the scores, run `idsearch.evaluate` again as described in the [README](README.md#run-it), and include the new files in `results/`. A test fails when a README and those files no longer agree.
