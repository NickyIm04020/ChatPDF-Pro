# Operations

Run one application process per data directory. A SQLite process guard rejects a second background worker. Work is serialized, including provider calls; this release targets small document collections, not high-concurrency deployments. Use a persistent local disk and an HTTPS reverse proxy with request/rate limits. Restrict backend access. Do not expose a local development server publicly.

The Dockerfile runs as a non-root user. Mount `/app/.data` as a writable persistent volume and inject environment variables. Docker deployment has not been exercised in this environment.

Workspace API tokens are integration credentials, not individual accounts. Multiple tokens mapped to one workspace share access. Rotate tokens in server configuration and restart. There is no account UI, RBAC, automatic retention or encryption at rest. Protect the data directory and backups. Back up the complete directory while the process is stopped.

Documents and retrieved text are sent to OpenAI; embeddings and document identifiers are stored in Pinecone. The application stores PDF text, files, chat history and usage locally. Review provider data policies for your documents. Usage counts currently cover answer generation only, not embeddings, retries, or a total dollar cost.

## Migrating from the original version

Use a fresh Pinecone index and data directory. Previous vectors used unscoped storage without stable document IDs. They are not imported into the workspace catalog automatically. Re-upload original PDFs through the authenticated API. Do not delete the old index until the replacement has been verified and you have a backup.

Uploads now return 202 with job status instead of waiting for indexing. Existing `/chat` callers must add a workspace token; use the returned conversation ID for follow-up history. Index creation is now an explicit operator step.

## Failure handling

Failed ingestion is visible in `/documents` and can be retried explicitly. Chunk IDs are stable across retries. Deleting documents stay hidden even when Pinecone is unavailable; cleanup resumes in the worker. Pinecone indexing is eventually consistent, so newly ready documents may take time to appear in dense search; local keyword retrieval can already find their text.

PDF parsing runs in the application process. Enforce trusted upload access and deploy resource limits; hostile PDF parsing is not isolated in a separate sandbox. No OCR, attachments other than PDFs, or trained reranker is included.

Provider references: [LangChain ChatOpenAI](https://docs.langchain.com/oss/python/integrations/chat/openai), [Pinecone deletion](https://docs.pinecone.io/guides/manage-data/delete-data).
