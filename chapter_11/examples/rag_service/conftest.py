# Shared fixtures for tests/. Lives here, not in tests/, so the app's bare imports
# (`from rag import ...`, `from main import app`) resolve: pytest puts this folder on sys.path.
import socket

import pytest
from httpx import ASGITransport, AsyncClient
from main import app
from models import generate_text
from qdrant_client import AsyncQdrantClient
from rag import vector_service


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "llm: needs a live LLM server on localhost:8001 (sh vllm_server.sh)"
    )


@pytest.fixture
async def db_client(monkeypatch):
    # Example 11-6, function-scoped: a fresh store per test, so no state leaks between tests.
    # shortcut: in-memory Qdrant is a fake, not a real replica; it keeps /upload from wiping the
    # real `knowledgebase` on :6333. For a real replica, point this at a throwaway container.
    client = AsyncQdrantClient(location=":memory:")
    monkeypatch.setattr(vector_service, "db_client", client)
    yield client
    await client.close()


@pytest.fixture
async def test_client(db_client, tmp_path, monkeypatch):
    # Example 11-21: httpx calls the app in-process, no server needed.
    # Depends on db_client so the app never touches the real Qdrant.
    monkeypatch.chdir(tmp_path)  # save_file writes to ./uploads
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client


@pytest.fixture
def llm_client():
    # generate_text never raises: it returns "Failed to ... VLLM" strings, which score ~75-82 Flesch
    # and would pass the readability bands. Skip when no server, fail on an error reply.
    with socket.socket() as s:
        s.settimeout(0.5)
        if s.connect_ex(("localhost", 8001)) != 0:
            pytest.skip("no LLM server on localhost:8001 - start it with: sh vllm_server.sh")

    async def invoke(prompt: str) -> str:
        response = await generate_text(prompt, temperature=0.0)
        if response.startswith("Failed to"):
            pytest.fail(f"LLM call failed: {response}")
        return response

    return invoke


def _make_pdf(text: str) -> bytes:
    # One page of Helvetica text with a correct xref, so PdfReader(strict=True) accepts it.
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R"
        b" /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    pdf = b"%PDF-1.4\n"
    offsets = []
    for number, obj in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf += b"%d 0 obj\n%s\nendobj\n" % (number, obj)
    xref = len(pdf)
    pdf += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    pdf += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    pdf += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return pdf


@pytest.fixture
def make_pdf():
    # /upload only accepts PDFs, and no PDF writer is installed
    return _make_pdf
