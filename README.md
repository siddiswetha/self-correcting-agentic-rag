# Self-Correcting Agentic RAG

A retrieval-augmented generation loop that checks its own citations and
either fixes itself or abstains, instead of answering unsupported.

## What it does
For each question:
1. **Retrieve** — TF-IDF cosine search (implemented from scratch) over a small
   synthetic company-policy corpus.
2. **Draft** — produce a cited answer. The default generator is an **offline
   extractive baseline** (copies the best-matching sentence). It is **not an
   LLM**. A real LLM can be plugged in via any callable
   `generator(query, scored_docs) -> list[Claim]`.
3. **Check** — a citation/support checker verifies every claim appears
   verbatim in its cited document and covers enough of the query terms.
4. **Self-correct or abstain** — if the checker fails, the query is rewritten
   (synonym expansion, e.g. "forgot my login" → "password reset sign in
   credentials") and retrieval runs again, up to `max_iterations`. If no
   rewrite helps, the system **abstains** rather than guessing.
5. **Trace** — every iteration (query, retrieved docs, checker verdict) is logged.

## Architecture
```
question ─► TF-IDF retrieve ─► draft cited claims ─► support checker
               ▲                                            │
               └──── rewrite query (if FAIL, ≤3 iters) ◄────┤
                                                            ├─ PASS ─► cited answer
                                                            └─ FAIL, no rewrite ─► abstain
```
Single file, Python 3 standard library only. No API keys, no pip installs.

## Run
```bash
python3 demo.py                          # pass / self-correct / abstain examples
python3 rag.py                           # full evaluation set
python3 -m unittest discover -s tests -v # 8 tests
```

## Measured results (real, from `python3 rag.py`)
Evaluation set: 18 questions (15 answerable, 3 must-abstain) over 10 synthetic docs.

| Metric | Result |
|---|---|
| Answered rate (answerable questions) | 1.000 (15/15) |
| Correct-citation rate | 1.000 (15/15) |
| Abstention correctness (unanswerable) | 1.000 (3/3) |
| Mean iterations | 1.222 (4 questions needed a rewrite loop) |
| Unit tests | 8 passing |

Perfect scores reflect the tiny, clean synthetic corpus and hand-written
synonym map — they show the loop mechanics work, not real-world accuracy.

## Limitations
- Synthetic personal project; not production, not deployed.
- Extractive baseline, not an LLM; answers are copied sentences.
- TF-IDF keyword retrieval only — no embeddings, no semantic search.
- Query rewriting is a small hand-written synonym map, not model-generated.
- Checker verifies verbatim support + term coverage; it cannot judge
  paraphrase faithfulness the way an LLM-based checker would need to.

## License
MIT — Swetha Siddi
