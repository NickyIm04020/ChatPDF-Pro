import secrets
from contextlib import asynccontextmanager
from pathlib import PurePath
from typing import Literal

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .config import Settings
from .rag import ChatPDFSystem


class QueryRequest(BaseModel):
    query: str = Field(min_length=3, max_length=4000)
    conversation_id: str | None = None
    retrieval: Literal["dense", "hybrid"] = "hybrid"


def create_app(settings=None, service=None, background=True):
    settings = settings or Settings.from_env()
    for token, workspace in settings.tokens.items():
        if len(token) < 32 or not workspace or len(workspace) > 100:
            raise ValueError("Workspace tokens require 32 characters and a nonempty workspace ID")
    system = service or ChatPDFSystem(settings)

    @asynccontextmanager
    async def lifespan(app):
        if background:
            system.start()
        yield
        system.close()

    app = FastAPI(title="ChatPDF Pro", version="2.0.0", lifespan=lifespan)
    app.state.system = system

    @app.middleware("http")
    async def bounded_body(request, call_next):
        from fastapi.responses import JSONResponse

        if request.method in {"POST", "PUT", "PATCH"}:
            parts = []
            size = 0
            async for part in request.stream():
                size += len(part)
                if size > settings.max_bytes + 65536:
                    return JSONResponse(status_code=413, content={"detail": "Request exceeds upload limit"})
                parts.append(part)
            request._body = b"".join(parts)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    def workspace(authorization: str = Header(default="")):
        supplied = authorization.removeprefix("Bearer ")
        for token, name in settings.tokens.items():
            if secrets.compare_digest(supplied.encode(), token.encode()):
                return name
        raise HTTPException(401, "Valid workspace credentials required")

    @app.exception_handler(KeyError)
    async def missing(request, exc):
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=404, content={"detail": "Record not found"})

    @app.get("/")
    def home():
        return {"name": "ChatPDF Pro", "docs": "/docs"}

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/upload", status_code=202)
    async def upload(file: UploadFile = File(...), owner=Depends(workspace)):
        name = PurePath((file.filename or "").replace("\\", "/")).name
        if not name.lower().endswith(".pdf") or len(name) > 200:
            raise HTTPException(422, "Upload a PDF with a filename under 200 characters")
        content = await file.read(settings.max_bytes + 1)
        await file.close()
        if len(content) > settings.max_bytes:
            raise HTTPException(413, "PDF exceeds upload limit")
        if not content.startswith(b"%PDF-"):
            raise HTTPException(422, "File is not a PDF")
        document, fresh = system.upload(owner, name, content)
        return {"document": document, "created": fresh}

    @app.get("/documents")
    def documents(owner=Depends(workspace)):
        return system.store.documents(owner)

    @app.get("/documents/{identifier}")
    def document(identifier: str, owner=Depends(workspace)):
        value = system.store.document(owner, identifier)
        if not value:
            raise HTTPException(404, "Document not found")
        return value

    @app.post("/documents/{identifier}/retry", status_code=202)
    def retry(identifier: str, owner=Depends(workspace)):
        with system.lock:
            value = document(identifier, owner)
            if value["status"] != "failed":
                raise HTTPException(409, "Only failed ingestion jobs can be retried")
            system.store.status(identifier, "queued")
        return {"status": "queued"}

    @app.delete("/documents/{identifier}", status_code=202)
    def delete(identifier: str, owner=Depends(workspace)):
        system.delete(owner, identifier)
        return {"status": "deleting"}

    @app.post("/chat")
    def chat(body: QueryRequest, owner=Depends(workspace)):
        try:
            return system.ask(owner, body.query, body.conversation_id, body.retrieval)
        except KeyError:
            raise HTTPException(404, "Conversation not found") from None
        except Exception:
            raise HTTPException(503, "Answer service unavailable; check provider configuration") from None

    return app


app = create_app()
