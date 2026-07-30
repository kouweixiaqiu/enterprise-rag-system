# Enterprise Knowledge Base RAG System

A reproducible enterprise document question-answering system covering document
ingestion, retrieval-oriented chunking, Dense and BM25 indexing, Hybrid search,
Cross-Encoder reranking, grounded answer generation with citations, evaluation,
and a FastAPI service with a small browser interface.

The repository has two deliberately isolated data planes:

- The fixed TechQA experiment layer preserves the accepted dataset, indexes,
  evaluation outputs, model revisions, and metrics.
- The runtime service starts with an empty corpus and stores uploaded documents
  under `data/runtime/` with independent index snapshots under
  `artifacts/runtime/`. Uploads never modify the TechQA artifacts.

## Architecture

```text
TXT / Markdown / PDF / DOCX
        │
        ▼
immutable upload → parser → paragraph-v1 chunks → SQLite status/job records
                                              │
                       ┌──────────────────────┴──────────────────────┐
                       ▼                                             ▼
              BGE + FAISS IndexFlatIP                         BM25S index
                       └──────────────────────┬──────────────────────┘
                                              ▼
                       Dense / BM25 / RRF Hybrid / Cross-Encoder
                                              │
                                              ▼
                     fixed Dense top-5 documents → grounded LLM answer
                                              │
                                              ▼
                                  answer + resolved citations
```

`src/enterprise_rag/data`, `retrieval`, `dense`, `sparse`, `rerank`, and
`generation` contain the reproducible experiment components. Runtime code lives
in `ingestion`, `runtime`, `service`, `db`, and `api`.

## Install

Python 3.12 is required.

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install -e ".[dev]"
```

The pinned model identities and retrieval settings remain in `configs/`.
Runtime paths, upload limit, port, and database settings are in
`configs/service.toml`. The default upload limit is 20 MB.

## Database migration

Migration is always explicit. Application startup never runs Alembic.

```bash
mkdir -p data/runtime
./.venv/bin/python -m alembic upgrade head
./.venv/bin/python -m alembic current
```

Do not use `Base.metadata.create_all` for a service database. Back up the SQLite
database and active index snapshot before future migrations.

## Run locally

```bash
./.venv/bin/uvicorn enterprise_rag.api.main:app \
  --host 0.0.0.0 --port 8000 --workers 1
```

Only one Uvicorn worker is supported because ingestion uses one persistent job
table plus one in-process queue and a file-locked index builder. Open
<http://localhost:8000/> for the demo page or <http://localhost:8000/docs> for
Swagger.

The service starts without an OpenRouter key. Upload and all search methods
remain usable; only `/api/v1/query` requires the key:

```bash
cp .env.example .env
# For local execution, enter the value without placing it in shell history:
read -rsp "OpenRouter API key: " OPENROUTER_API_KEY
export OPENROUTER_API_KEY
```

The key is read only from the environment at query time. It is not stored in
the database, logs, API responses, page, or generated artifacts.

## Upload and document lifecycle

Supported inputs are UTF-8 `.txt`, `.md`/`.markdown`, text-based `.pdf`, and
`.docx`:

```bash
curl -F "file=@manual.txt" http://localhost:8000/api/v1/documents
curl -F "file=@guide.md" http://localhost:8000/api/v1/documents
curl -F "file=@datasheet.pdf" http://localhost:8000/api/v1/documents
curl -F "file=@runbook.docx" http://localhost:8000/api/v1/documents
```

The response contains a document ID and ingestion job ID. Poll:

```bash
curl http://localhost:8000/api/v1/ingestion-jobs/JOB_ID
curl http://localhost:8000/api/v1/documents/DOCUMENT_ID
```

Ingestion progresses through:

```text
uploaded → parsing → chunking → embedding → indexing → ready
                                                    ↘ failed
```

Failed documents can be retried with
`POST /api/v1/documents/{id}/retry`. Deletion is asynchronous:

```text
ready → deleting → indexing → deleted
```

A document becomes ready only after a verified snapshot containing it is
active. Failed builds preserve the previous active snapshot. Deleting the final
document activates an explicit empty snapshot.

## Search and query

Search supports `dense`, `bm25`, `hybrid`, and `reranker`:

```bash
curl -X POST http://localhost:8000/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{"question":"How do I reset the controller?","method":"hybrid","top_k":5}'
```

The formal reranker remains the CUDA, float32
`BAAI/bge-reranker-base` configuration. It is loaded lazily. A CPU-only service
returns an explicit unavailable error instead of silently selecting a different
model or retrieval method.

Grounded generation always uses runtime Dense retrieval, at most five unique
documents, and one highest-ranked chunk per document:

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What recovery procedure does the manual specify?"}'
```

The fixed generation parameters are temperature 0, seed 42, max tokens 512,
`n=1`, and non-streaming structured output. Returned citations resolve to the
uploaded filename, document, chunk, and exact extracted-text character range.

## Health and status

- `/health/live` checks only that the process is running.
- `/health/ready` distinguishes migration-required, empty-corpus, indexed, and
  corrupt/unavailable-index states. A migrated empty corpus is healthy.
- `/api/v1/system/status` reports aggregate document, job, and active snapshot
  state without paths or secrets.

## Docker

The app command never performs migration. Run migration explicitly, then start:

```bash
docker compose --profile tools run --rm migrate
docker compose up --build app
```

Named volumes preserve the runtime database/uploads, runtime indexes, and model
cache. The container intentionally runs one Uvicorn worker. The default Dense
runtime is CPU-reproducible; the container does not pretend that the fixed CUDA
reranker baseline is available on CPU.

## Tests

All automated tests are offline and use fake encoders, fake rerankers, fake
OpenRouter transports, temporary databases, and temporary index directories:

```bash
./.venv/bin/pytest -q
./.venv/bin/python -m pip check
./.venv/bin/python -m compileall -q src scripts tests
./.venv/bin/python -m alembic check
```

## Fixed TechQA results

The fixed corpus contains 496 documents, 2,701 chunks, 450 TRAIN questions and
160 DEV questions. Decontaminated DEV has 147 questions.

| Method, decontaminated DEV | R@1 | R@3 | R@5 | MRR |
|---|---:|---:|---:|---:|
| Dense | 0.8095 | 0.9456 | 0.9660 | 0.8813 |
| BM25 | 0.8367 | 0.8844 | 0.9388 | 0.8730 |
| RRF Hybrid | 0.8435 | 0.9388 | 0.9456 | 0.8964 |
| Cross-Encoder | 0.7211 | 0.8299 | 0.9116 | 0.7995 |

The fixed Dense strategy was retained for generation because it had the best
TRAIN Recall@5 among the five-document context candidates. On 158 generation
questions, the fixed run produced citation precision 0.8175, citation presence
0.9815, gold-document citation rate 0.8544, token F1 0.3161, and ROUGE-L F1
0.2464. Token F1 and ROUGE-L are deterministic text-overlap measurements; they
are not factual-correctness rates.

## Boundaries

- No OCR: scanned PDFs without extractable text are rejected.
- SQLite, a single process queue, and one Uvicorn worker target a local MVP, not
  distributed ingestion.
- Runtime mutation rebuilds the complete small runtime corpus.
- The formal Cross-Encoder requires CUDA.
- Answer generation depends on an external OpenRouter model and is not bitwise
  deterministic even with fixed request parameters.
- There is no authentication, multi-user authorization, query history, complex
  frontend, Graph RAG, or alternate vector database.
