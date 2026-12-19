"""Unit tests: one function each, no Qdrant, no model (Examples 11-1 to 11-4, 11-12)."""

import json
from pathlib import Path

import pytest
from dependencies import get_rag_content
from qdrant_client.http.models import ScoredPoint
from rag import vector_service
from rag.transform import clean, load
from schemas import TextModelRequest
from scraper import extract_urls, parse_inner_text


# Examples 11-1 and 11-3: the app's chunker is `load`. One test, every kind of test data.
@pytest.mark.parametrize(
    ("text", "chunk_size", "expected"),
    [
        ("abcde", 2, ["ab", "cd", "e"]),  # valid
        ("", 3, []),  # empty
        ("abc", 5, ["abc"]),  # boundary: chunk bigger than the file
        ("abcde", 0, ValueError),  # invalid
        ("x" * 10_000, 1000, ["x" * 1000] * 10),  # huge
    ],
)
async def test_load_chunks_file(tmp_path, text, chunk_size, expected):
    path = tmp_path / "doc.txt"
    path.write_text(text, encoding="utf-8")
    if expected is ValueError:
        with pytest.raises(ValueError):
            [chunk async for chunk in load(str(path), chunk_size)]
    else:
        assert [chunk async for chunk in load(str(path), chunk_size)] == expected


# Example 11-4: test data from JSON, loaded by a plain function (parametrize runs before fixtures).
def load_clean_cases():
    with (Path(__file__).parent / "data" / "clean_cases.json").open(encoding="utf-8") as f:
        return json.load(f)


@pytest.mark.parametrize("case", load_clean_cases())
def test_clean(case):
    assert clean(case["text"]) == case["expected"]


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        (
            "Summarise https://en.wikipedia.org/wiki/FastAPI please",
            ["https://en.wikipedia.org/wiki/FastAPI"],
        ),
        ("no links here", []),
        ("http://a.com and https://b.org/x", ["http://a.com", "https://b.org/x"]),
    ],
)
def test_extract_urls(prompt, expected):
    assert extract_urls(prompt) == expected


# Example 11-2: a shared fixture, module-scoped and immutable (a str) so no test can change it.
@pytest.fixture(scope="module")
def wiki_html():
    return '<html><body><div id="bodyContent">FastAPI is a web framework</div></body></html>'


def test_parse_inner_text_reads_body_content(wiki_html):
    assert parse_inner_text(wiki_html) == "FastAPI is a web framework"


def test_parse_inner_text_without_body_content():
    assert parse_inner_text("<html><body><p>not a wiki page</p></body></html>") == ""


# Example 11-12: double only the dependencies (embedder, vector store). The joining stays real.
async def test_get_rag_content_joins_retrieved_chunks(mocker):
    mocker.patch("dependencies.embed", return_value=[0.1, 0.2])
    search = mocker.patch.object(
        vector_service,
        "search",
        return_value=[
            ScoredPoint(id=0, version=0, score=0.9, payload={"original_text": "first"}),
            ScoredPoint(id=1, version=0, score=0.8, payload={"original_text": "second"}),
        ],
    )

    content = await get_rag_content(TextModelRequest(prompt="question"))

    assert content == "first\nsecond"
    search.assert_called_once_with("knowledgebase", [0.1, 0.2], 3, 0.6)


async def test_get_rag_content_is_empty_when_store_fails(mocker):
    mocker.patch("dependencies.embed", return_value=[0.1])
    mocker.patch.object(vector_service, "search", side_effect=ConnectionError("qdrant down"))

    assert await get_rag_content(TextModelRequest(prompt="question")) == ""
