"""Integration tests: the retrieval subsystem, i.e. the real embedder plus the vector store
(Examples 11-14, 11-15). Uses the app's own search settings: top 3, score threshold 0.6."""

import pytest
from rag import vector_service
from rag.transform import embed


# Example 11-14
def calculate_recall(expected: list[int], retrieved: list[int]) -> float:
    return len(set(expected) & set(retrieved)) / len(expected)


def calculate_precision(expected: list[int], retrieved: list[int]) -> float:
    if not retrieved:
        return 0.0
    return len(set(expected) & set(retrieved)) / len(retrieved)


def test_metrics_match_the_book():
    expected, retrieved = [1, 2, 3, 4, 5], [2, 3, 6, 7]
    assert calculate_recall(expected, retrieved) == 0.4
    assert calculate_precision(expected, retrieved) == 0.5


DOCS = [
    "FastAPI is a modern Python web framework for building APIs.",  # 0
    "Uvicorn is an ASGI server that runs FastAPI applications.",  # 1
    "Qdrant is a vector database that stores embeddings for search.",  # 2
    "Embeddings turn text into vectors so similar meanings are close.",  # 3
    "Sourdough bread needs flour, water, salt and a starter.",  # 4
    "Bake the loaf at 230 degrees Celsius for forty minutes.",  # 5
]


@pytest.fixture
async def knowledgebase(db_client):
    await vector_service.create_collection("test", 768)
    for doc in DOCS:  # create() uses the point count as the id, so ids match DOCS indexes
        await vector_service.create("test", embed(doc), doc, "docs.txt")
    return "test"


# Example 11-15
@pytest.mark.parametrize(
    ("query", "expected_ids"),
    [
        ("Which framework do I use to build a Python API?", [0, 1]),
        ("Where do I store vectors for semantic search?", [2, 3]),
        ("How do I bake bread?", [4, 5]),
    ],
)
async def test_retrieval_subsystem(knowledgebase, query, expected_ids):
    points = await vector_service.search(knowledgebase, embed(query), 3, 0.6)
    retrieved_ids = [point.id for point in points]

    assert calculate_recall(expected_ids, retrieved_ids) >= 0.5
    assert calculate_precision(expected_ids, retrieved_ids) >= 0.66


async def test_unrelated_query_retrieves_nothing(knowledgebase):
    # The 0.6 threshold exists so off-topic questions add no noise to the prompt
    points = await vector_service.search(
        knowledgebase, embed("Who won the 1998 World Cup?"), 3, 0.6
    )
    assert points == []
