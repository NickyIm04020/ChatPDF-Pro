# ChatPDF Pro

A document question-answering API built with FastAPI, LangChain, OpenAI and Pinecone. Upload text PDFs, track ingestion, and ask questions with document/page citations. Each workspace has its own documents and conversations.

## Run locally

Use Python 3.12:

```sh
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env`. Set your OpenAI and Pinecone keys, `OPENAI_MODEL`, and `PINECONE_INDEX_NAME`. Use a Pinecone vector index with 1536 dimensions and cosine similarity for `text-embedding-3-small`; the application does not create paid infrastructure automatically.

Set `WORKSPACE_TOKENS` to a JSON object mapping random API tokens to workspace names. Generate each token with `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Tokens need at least 32 characters. Keep them server-side and never commit them.

```sh
uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Open `/docs` for the API. Supply `Authorization: Bearer <token>` for protected endpoints. An empty token map denies all document access. The service can start without provider credentials, but ingestion and document answers require configured providers.

## API

| Method | Endpoint | Behavior |
| --- | --- | --- |
| POST | `/upload` | Accept a PDF; return its document/job ID and duplicate status |
| GET | `/documents` | List this workspace's documents and ingestion status |
| GET | `/documents/{id}` | Inspect a job: queued, processing, ready, failed, deleting |
| POST | `/documents/{id}/retry` | Retry failed ingestion |
| DELETE | `/documents/{id}` | Hide the document immediately and queue vector cleanup |
| POST | `/chat` | Answer with an optional conversation ID and retrieval mode |
| GET | `/health` | Process health; does not verify external services |

Example chat body:

```json
{"query":"What is the warranty period?","conversation_id":null,"retrieval":"hybrid"}
```

The response includes `conversation_id`, `answer`, `supported`, page-numbered `sources` with excerpts, and answer token/latency measurements. Reuse the conversation ID for follow-ups. Unknown or foreign conversation IDs return 404.

## How it works

Uploads are capped at 20 MiB, 500 pages and 10,000 chunks. The catalog records a content hash per workspace; duplicate uploads return the existing document. Files use generated IDs on disk, never client paths. Scanned PDFs need OCR before upload.

A background worker parses one document at a time, splits text into overlapping chunks and upserts deterministic vector IDs. Jobs survive restarts. Pinecone namespaces separate workspaces; a local catalog filter also rejects stale, unknown and deleted vector matches.

Hybrid retrieval combines BM25-style keyword ranking and dense search with reciprocal-rank fusion. `retrieval="dense"` exposes the baseline. This is rank fusion, not a trained cross-encoder reranker. Retrieved text and conversation history are passed as untrusted context. Structured responses must reference supplied chunk IDs; missing or invalid citations produce an unsupported response. Valid source IDs alone do not prove factual correctness—review the excerpts.

Deletion immediately excludes the document from retrieval and clears workspace conversation messages that might retain its text. Remote cleanup retries until it succeeds. Other conversations in that workspace also lose their history as a conservative deletion policy.

## Repository

```text
app/
  main.py        HTTP routes, authentication and request limits
  config.py      Environment configuration
  storage.py     SQLite catalog, conversation history and usage
  ingest.py      Page-aware PDF parsing and chunking
  retrieval.py   Keyword ranking and rank fusion
  provider.py    OpenAI/LangChain and Pinecone adapters
  rag.py         Ingestion lifecycle and grounded answer flow
tests/           Regression tests with controlled provider fixtures
scripts/         Retrieval evaluation runner
docs/            Deployment and validation notes
```

`requirements.txt` retains the original alphabetized, pinned-package style. It contains the resolved environment, including the test runner. Removed packages are no longer used; both `pinecone-client` and `pinecone` are not installed together.

## Checks

```sh
python -m pytest -q
python check_install.py
```

See [validation](docs/validation.md) for what was tested and how to evaluate your own documents, and [operations](docs/operations.md) before deploying or migrating an existing index.
