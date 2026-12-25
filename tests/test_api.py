import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.provider import GroundedAnswer
from app.rag import ChatPDFSystem
from app.retrieval import fuse, keyword_rank

A = "a" * 32
B = "b" * 32


class Provider:
    def __init__(self):
        self.histories = []
        self.deleted = []
        self.ids = []
        self.invalid = False

    def search(self, workspace, question):
        return self.ids

    def answer(self, question, history, chunks):
        self.histories.append(history)
        return GroundedAnswer(
            supported=True,
            answer="The warranty lasts two years.",
            source_ids=["invented"] if self.invalid else [chunks[0]["id"]],
        ), 10

    def delete(self, workspace, document):
        self.deleted.append((workspace, document))

    def upsert(self, workspace, chunks):
        self.ids.extend(c["id"] for c in chunks)


@pytest.fixture
def setup(tmp_path):
    settings = Settings(data=tmp_path, tokens={A: "alpha", B: "beta"})
    provider = Provider()
    service = ChatPDFSystem(settings, provider)
    with TestClient(create_app(settings, service, background=False)) as client:
        client.headers["Authorization"] = "Bearer " + A
        yield client, service, provider


def seed(service, provider, workspace="alpha"):
    identifier, _ = service.store.reserve(workspace, "digest", "guide.pdf")
    chunk = identifier + "-0"
    with service.store.db() as db:
        db.execute(
            "INSERT INTO chunks VALUES (?,?,?,?,?)",
            (chunk, identifier, workspace, 1, "The product warranty lasts two years."),
        )
    service.store.status(identifier, "ready")
    provider.ids.append(chunk)
    return identifier


def test_authentication(setup):
    client, _, _ = setup
    assert client.get("/documents", headers={"Authorization": ""}).status_code == 401


def test_upload_deduplication_and_safe_filename(setup):
    client, service, _ = setup
    one = client.post(
        "/upload", files={"file": ("../../secret.pdf", b"%PDF-1.7\nfixture", "application/pdf")}
    ).json()
    two = client.post(
        "/upload", files={"file": ("again.pdf", b"%PDF-1.7\nfixture", "application/pdf")}
    ).json()
    assert one["created"] and not two["created"]
    assert one["document"]["id"] == two["document"]["id"]
    assert one["document"]["name"] == "secret.pdf"
    assert (service.settings.data / (one["document"]["id"] + ".pdf")).exists()


@pytest.mark.parametrize(
    "name,data,status",
    [("x.txt", b"%PDF-", 422), ("x.pdf", b"not pdf", 422), ("x.pdf", b"%PDF-" + b"x" * 100, 413)],
)
def test_upload_limits(setup, name, data, status):
    client, service, _ = setup
    service.settings.max_bytes = 100
    assert client.post("/upload", files={"file": (name, data)}).status_code == status


def test_workspace_and_conversation_isolation(setup):
    client, service, provider = setup
    identifier = seed(service, provider)
    response = client.post("/chat", json={"query": "How long is the warranty?"}).json()
    assert response["supported"] and response["sources"][0]["page"] == 1
    client.headers["Authorization"] = "Bearer " + B
    assert client.get("/documents").json() == []
    assert client.delete("/documents/" + identifier).status_code == 404
    assert (
        client.post(
            "/chat", json={"query": "Tell me more", "conversation_id": response["conversation_id"]}
        ).status_code
        == 404
    )
    assert not client.post("/chat", json={"query": "What is the warranty?"}).json()["supported"]


def test_invalid_citation_abstains(setup):
    client, service, provider = setup
    seed(service, provider)
    provider.invalid = True
    assert not client.post("/chat", json={"query": "What is the warranty?"}).json()["supported"]


def test_deletion_filters_stale_vectors_and_clears_history(setup):
    client, service, provider = setup
    identifier = seed(service, provider)
    result = client.post("/chat", json={"query": "What is the warranty?"}).json()
    assert client.delete("/documents/" + identifier).status_code == 202
    response = client.post(
        "/chat", json={"query": "Repeat it", "conversation_id": result["conversation_id"]}
    ).json()
    assert not response["supported"]
    service.process(service.store.document("alpha", identifier))
    assert service.store.document("alpha", identifier) is None
    assert provider.deleted == [("alpha", identifier)]


def test_ingestion_failure_and_retry(setup):
    client, service, _ = setup
    result = client.post("/upload", files={"file": ("bad.pdf", b"%PDF-broken")}).json()["document"]
    service.process(result)
    assert service.store.document("alpha", result["id"])["status"] == "failed"
    assert client.post("/documents/" + result["id"] + "/retry").status_code == 202
    assert client.post("/documents/" + result["id"] + "/retry").status_code == 409


def test_keyword_and_fusion():
    chunks = [
        {"id": "a", "text": "warranty lasts two years"},
        {"id": "b", "text": "shipping takes five days"},
    ]
    assert keyword_rank("warranty", chunks) == ["a"]
    assert fuse(["a", "b"], ["a"])[0] == "a"


def test_real_pdf_ingestion_and_restart(setup):
    import io

    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    client, service, provider = setup
    writer = PdfWriter()
    page = writer.add_blank_page(width=400, height=400)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})}
    )
    content = DecodedStreamObject()
    content.set_data(b"BT /F1 12 Tf 20 200 Td (The warranty lasts two years.) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(content)
    buffer = io.BytesIO()
    writer.write(buffer)
    document = client.post("/upload", files={"file": ("guide.pdf", buffer.getvalue())}).json()["document"]
    service.process(document)
    assert service.store.document("alpha", document["id"])["status"] == "ready"
    assert service.store.chunks("alpha")[0]["page"] == 1
    restarted = ChatPDFSystem(service.settings, provider)
    assert restarted.ask("alpha", "What is the warranty?")["supported"]
    assert len(restarted.store.documents("alpha")) == 1


def test_cleanup_failure_remains_hidden(setup):
    client, service, provider = setup
    identifier = seed(service, provider)

    def failing_delete(*args):
        raise TimeoutError("provider unavailable")

    provider.delete = failing_delete
    client.delete("/documents/" + identifier)
    service.process(service.store.document("alpha", identifier))
    assert service.store.document("alpha", identifier)["status"] == "deleting"
    assert not service.store.chunks("alpha")


def test_same_file_allowed_in_separate_workspaces(setup):
    client, _, _ = setup
    first = client.post("/upload", files={"file": ("a.pdf", b"%PDF-identical")}).json()["document"]
    client.headers["Authorization"] = "Bearer " + B
    second = client.post("/upload", files={"file": ("a.pdf", b"%PDF-identical")}).json()["document"]
    assert first["id"] != second["id"]


def test_worker_guard(setup):
    _, service, provider = setup
    service.start()
    other = ChatPDFSystem(service.settings, provider)
    with pytest.raises(RuntimeError, match="one ChatPDF worker"):
        other.start()
    service.close()
    other.close()
