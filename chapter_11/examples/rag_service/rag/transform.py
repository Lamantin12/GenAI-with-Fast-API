import re
from typing import Any, AsyncGenerator

import aiofiles
import torch
from transformers import AutoModel, AutoTokenizer

DEFAULT_CHUNK_SIZE = 1024 * 1024 * 50  # 50 megabytes

# The book's jinaai/jina-embeddings-v2-base-en fails on transformers 5 (no transformers.onnx).
# bge-base-en-v1.5 is also 768-dimensional, so the collection size stays the same.
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
embedder = AutoModel.from_pretrained(EMBEDDING_MODEL)


async def load(filepath: str, chunk_size: int = DEFAULT_CHUNK_SIZE) -> AsyncGenerator[str, Any]:
    # Example 11-1's guard: read(0) returns "" and would silently store nothing
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than 0")
    async with aiofiles.open(filepath, "r", encoding="utf-8") as f:
        while chunk := await f.read(chunk_size):
            yield chunk


def clean(text: str) -> str:
    t = text.replace("\n", " ")
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"\. ,", "", t)
    t = t.replace("..", ".")
    t = t.replace(". .", ".")
    cleaned_text = t.replace("\n", " ").strip()
    return cleaned_text


def embed(text: str) -> list[float]:
    inputs = tokenizer(text, truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        cls = embedder(**inputs).last_hidden_state[0, 0]  # bge uses the [CLS] token as the embedding
    return torch.nn.functional.normalize(cls, dim=0).tolist()
