"""E2E tests through the HTTP API (Examples 11-21 to 11-23).

The book's 11-23 (kept as-is in ../../11-23.py) cannot pass against this app: /upload only takes
PDFs, the route is /generate/text, the body key is `prompt`, and the answer is in `content`.
"""

import pytest
from rag.transform import embed

FACT = "Ali Parandeh is a software engineer"
QUESTION = "Who is Ali Parandeh?"


async def upload(test_client, make_pdf):
    # "bio", not "...pdf...": the app derives the .txt path with filepath.replace("pdf", "txt")
    files = {"file": ("bio.pdf", make_pdf(FACT), "application/pdf")}
    return await test_client.post("/upload", files=files)


async def test_upload_rejects_non_pdf(test_client):
    # 11-23's exact upload: invalid data for this app
    files = {"file": ("test.txt", FACT.encode(), "text/plain")}
    response = await test_client.post("/upload", files=files)
    assert response.status_code == 400


# Example 11-22, vertical: upload -> extract -> chunk -> embed -> store
async def test_upload_file(test_client, db_client, make_pdf):
    response = await upload(test_client, make_pdf)
    assert response.status_code == 200

    # ASGITransport waits for the background tasks, so the store is filled by now
    result = await db_client.query_points("knowledgebase", query=embed(QUESTION), limit=1)
    assert result.points[0].payload["source"] == "bio.txt"
    assert FACT in result.points[0].payload["original_text"]


# Example 11-23, horizontal: upload, then ask. The LLM is a spy: this checks the uploaded fact
# reaches the model's prompt, which is the app's job; what the model does with it is not.
async def test_rag_user_workflow(test_client, make_pdf, mocker):
    generate = mocker.patch("main.generate_text", return_value=f"{FACT}.")

    assert (await upload(test_client, make_pdf)).status_code == 200
    response = await test_client.post("/generate/text", json={"prompt": QUESTION})

    assert response.status_code == 200
    assert response.json()["content"] == f"{FACT}."
    prompt = generate.call_args.args[0]
    assert prompt.startswith(QUESTION)
    assert FACT in prompt


# The book's companion test: before any upload there is no context. Catches a store leaking
# between tests.
async def test_no_context_before_upload(test_client, mocker):
    generate = mocker.patch("main.generate_text", return_value="I don't know.")

    response = await test_client.post("/generate/text", json={"prompt": QUESTION})

    assert response.status_code == 200
    assert FACT not in generate.call_args.args[0]


# The same two journeys against the real model: slow, probabilistic, run on demand.
@pytest.mark.llm
async def test_rag_user_workflow_live(llm_client, test_client, make_pdf):
    assert (await upload(test_client, make_pdf)).status_code == 200
    response = await test_client.post("/generate/text", json={"prompt": QUESTION, "temperature": 0})
    assert response.status_code == 200
    assert "software engineer" in response.json()["content"].lower()


@pytest.mark.llm
async def test_i_dont_know_before_upload_live(llm_client, test_client):
    # Anything but "I don't know" means hallucination (or leaked state). The app's system prompt
    # is only "You are an AI assistant", so TinyLlama is likely to fail this one.
    response = await test_client.post("/generate/text", json={"prompt": QUESTION, "temperature": 0})
    assert "i don't know" in response.json()["content"].lower()
