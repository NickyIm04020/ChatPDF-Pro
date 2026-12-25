from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


def extract(path, document, workspace):
    reader = PdfReader(path)
    if reader.is_encrypted:
        raise ValueError("Encrypted PDFs are not supported")
    if len(reader.pages) > 500:
        raise ValueError("PDF exceeds 500 pages")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = []
    for page_number, page in enumerate(reader.pages, 1):
        text = page.extract_text() or ""
        for text in splitter.split_text(text):
            chunks.append(
                {
                    "id": f"{document}-{len(chunks)}",
                    "document_id": document,
                    "workspace": workspace,
                    "page": page_number,
                    "text": text,
                }
            )
            if len(chunks) > 10000:
                raise ValueError("PDF exceeds text processing limit")
    if not chunks:
        raise ValueError("No readable text; scanned PDFs require OCR before upload")
    return chunks
