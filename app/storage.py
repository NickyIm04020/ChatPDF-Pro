import json
import sqlite3
from contextlib import contextmanager
from uuid import uuid4


class Store:
    def __init__(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "catalog.sqlite3"
        with self.db() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY, workspace TEXT NOT NULL, digest TEXT NOT NULL,
                    name TEXT NOT NULL, status TEXT NOT NULL, error TEXT,
                    UNIQUE(workspace,digest));
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY, document_id TEXT NOT NULL, workspace TEXT NOT NULL,
                    page INTEGER NOT NULL, text TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY, workspace TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY, conversation TEXT NOT NULL, role TEXT NOT NULL,
                    content TEXT NOT NULL, sources TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS usage (
                    id INTEGER PRIMARY KEY, workspace TEXT NOT NULL, conversation TEXT NOT NULL,
                    latency_ms REAL NOT NULL, tokens INTEGER NOT NULL);
            """)

    @contextmanager
    def db(self):
        with sqlite3.connect(self.path, timeout=20) as db:
            db.row_factory = sqlite3.Row
            yield db

    def document(self, workspace, identifier):
        with self.db() as db:
            row = db.execute(
                "SELECT * FROM documents WHERE workspace=? AND id=?", (workspace, identifier)
            ).fetchone()
            return dict(row) if row else None

    def documents(self, workspace):
        with self.db() as db:
            return [
                dict(r)
                for r in db.execute(
                    "SELECT * FROM documents WHERE workspace=? ORDER BY rowid DESC", (workspace,)
                )
            ]

    def reserve(self, workspace, digest, name):
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute(
                "SELECT id FROM documents WHERE workspace=? AND digest=?", (workspace, digest)
            ).fetchone()
            if old:
                return old[0], False
            identifier = uuid4().hex
            db.execute(
                "INSERT INTO documents VALUES (?,?,?,?,?,NULL)",
                (identifier, workspace, digest, name, "queued"),
            )
            return identifier, True

    def status(self, identifier, status, error=None):
        with self.db() as db:
            db.execute("UPDATE documents SET status=?,error=? WHERE id=?", (status, error, identifier))

    def chunks(self, workspace):
        with self.db() as db:
            return [
                dict(r)
                for r in db.execute(
                    """SELECT c.*,d.name FROM chunks c JOIN documents d
                ON c.document_id=d.id WHERE c.workspace=? AND d.status='ready' """,
                    (workspace,),
                )
            ]

    def conversation(self, workspace, identifier=None):
        with self.db() as db:
            if identifier:
                if not db.execute(
                    "SELECT 1 FROM conversations WHERE id=? AND workspace=?", (identifier, workspace)
                ).fetchone():
                    raise KeyError("Conversation not found")
            else:
                identifier = uuid4().hex
                db.execute("INSERT INTO conversations VALUES (?,?)", (identifier, workspace))
            history = [
                dict(r)
                for r in db.execute(
                    "SELECT role,content,sources FROM messages WHERE conversation=? ORDER BY id DESC LIMIT 12",
                    (identifier,),
                )
            ][::-1]
            return identifier, history

    def record(self, workspace, conversation, question, answer, sources, latency, tokens):
        with self.db() as db:
            db.executemany(
                "INSERT INTO messages(conversation,role,content,sources) VALUES (?,?,?,?)",
                [
                    (conversation, "user", question, "[]"),
                    (conversation, "assistant", answer, json.dumps(sources)),
                ],
            )
            db.execute(
                "INSERT INTO usage(workspace,conversation,latency_ms,tokens) VALUES (?,?,?,?)",
                (workspace, conversation, latency, tokens),
            )
