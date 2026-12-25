import hashlib
import sqlite3
import threading
import time

from .ingest import extract
from .provider import Provider
from .retrieval import fuse, keyword_rank
from .storage import Store


class ChatPDFSystem:
    def __init__(self, settings, provider=None):
        self.settings = settings
        self.store = Store(settings.data)
        self._provider = provider
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.worker = None
        self.guard = None

    @property
    def provider(self):
        if self._provider is None:
            self._provider = Provider(self.settings)
        return self._provider

    def upload(self, workspace, name, content):
        digest = hashlib.sha256(content).hexdigest()
        with self.lock:
            identifier, fresh = self.store.reserve(workspace, digest, name)
            if fresh:
                path = self.settings.data / (identifier + ".pdf")
                try:
                    path.write_bytes(content)
                except OSError:
                    self.store.status(identifier, "failed", "File storage unavailable")
                    raise
            return self.store.document(workspace, identifier), fresh

    def start(self):
        self.guard = sqlite3.connect(
            self.settings.data / "worker.lock.sqlite3", timeout=0, check_same_thread=False
        )
        try:
            self.guard.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError:
            self.guard.close()
            self.guard = None
            raise RuntimeError("Run only one ChatPDF worker per data directory") from None
        with self.store.db() as db:
            db.execute("UPDATE documents SET status='queued' WHERE status='processing'")
        self.worker = threading.Thread(target=self.loop, daemon=True)
        self.worker.start()

    def loop(self):
        while not self.stop.is_set():
            with self.store.db() as db:
                rows = [
                    dict(r)
                    for r in db.execute("SELECT * FROM documents WHERE status IN ('queued','deleting')")
                ]
            for row in rows:
                if self.stop.is_set():
                    break
                self.process(row)
            self.stop.wait(1)

    def process(self, document):
        with self.lock:
            identifier, workspace = document["id"], document["workspace"]
            current = self.store.document(workspace, identifier)
            if not current or current["status"] not in {"queued", "deleting"}:
                return
            if current["status"] == "deleting":
                try:
                    self.provider.delete(workspace, identifier)
                    with self.store.db() as db:
                        db.execute("DELETE FROM chunks WHERE document_id=?", (identifier,))
                        db.execute("DELETE FROM documents WHERE id=?", (identifier,))
                    (self.settings.data / (identifier + ".pdf")).unlink(missing_ok=True)
                except Exception:
                    self.store.status(identifier, "deleting", "Index cleanup pending; retrying")
                return
            self.store.status(identifier, "processing")
            try:
                chunks = extract(self.settings.data / (identifier + ".pdf"), identifier, workspace)
                self.provider.upsert(workspace, chunks)
                with self.store.db() as db:
                    db.execute("DELETE FROM chunks WHERE document_id=?", (identifier,))
                    db.executemany(
                        "INSERT INTO chunks VALUES (?,?,?,?,?)",
                        [(c["id"], identifier, workspace, c["page"], c["text"]) for c in chunks],
                    )
                    db.execute("UPDATE documents SET status='ready',error=NULL WHERE id=?", (identifier,))
            except ValueError:
                self.store.status(identifier, "failed", "PDF parsing or provider validation failed")
            except Exception:
                self.store.status(
                    identifier, "failed", "Ingestion failed; check provider configuration and retry"
                )

    def delete(self, workspace, identifier):
        with self.lock:
            if not self.store.document(workspace, identifier):
                raise KeyError(identifier)
            self.store.status(identifier, "deleting")
            # Histories can quote a removed source. Clear workspace history immediately.
            with self.store.db() as db:
                db.execute(
                    "DELETE FROM messages WHERE conversation IN (SELECT id FROM conversations WHERE workspace=?)",
                    (workspace,),
                )

    def ask(self, workspace, question, conversation=None, mode="hybrid"):
        started = time.perf_counter()
        with self.lock:
            conversation, history = self.store.conversation(workspace, conversation)
            chunks = self.store.chunks(workspace)
            known = {c["id"]: c for c in chunks}
            retrieval_query = " ".join(
                [m["content"] for m in history if m["role"] == "user"][-2:] + [question]
            )
            dense = self.provider.search(workspace, retrieval_query) if chunks else []
            dense = [identifier for identifier in dense if identifier in known]
            ranking = dense[:5] if mode == "dense" else fuse(dense, keyword_rank(retrieval_query, chunks), 5)
            evidence = [known[identifier] for identifier in ranking]
            sources = []
            answer = "I could not find enough information in your documents to answer that question."
            tokens = 0
            if evidence:
                result, tokens = self.provider.answer(question, history, evidence)
                allowed = {c["id"]: c for c in evidence}
                if result.supported and result.source_ids and all(i in allowed for i in result.source_ids):
                    answer = result.answer
                    sources = [
                        {
                            "chunk_id": i,
                            "document_id": allowed[i]["document_id"],
                            "file": allowed[i]["name"],
                            "page": allowed[i]["page"],
                            "excerpt": allowed[i]["text"],
                        }
                        for i in dict.fromkeys(result.source_ids)
                    ]
            latency = round((time.perf_counter() - started) * 1000, 2)
            self.store.record(workspace, conversation, question, answer, sources, latency, tokens)
            return {
                "conversation_id": conversation,
                "answer": answer,
                "sources": sources,
                "supported": bool(sources),
                "usage": {"answer_tokens": tokens, "latency_ms": latency},
                "retrieval": mode,
            }

    def close(self):
        self.stop.set()
        if self.worker:
            self.worker.join()
        if self.guard:
            self.guard.close()
            self.guard = None
