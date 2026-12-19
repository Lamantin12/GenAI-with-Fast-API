from fastapi import Body
from loguru import logger

from rag import vector_service
from rag.transform import embed
from schemas import TextModelRequest
from scraper import extract_urls, fetch_all


async def get_urls_content(body: TextModelRequest = Body(...)) -> str:
    urls = extract_urls(body.prompt)
    if urls:
        try:
            urls_content = await fetch_all(urls)
            return urls_content
        except Exception as e:
            logger.warning(f"Failed to fetch one or several URls - Error: {e}")
    return ""


async def get_rag_content(body: TextModelRequest = Body(...)) -> str:
    # Without this, chat fails until the first PDF upload creates the collection
    try:
        # 0.6, not the book's 0.7: bge scores lower than jina (related ~0.7-0.8, unrelated ~0.4)
        rag_content = await vector_service.search("knowledgebase", embed(body.prompt), 3, 0.6)
    except Exception as e:
        logger.warning(f"Failed to search the knowledgebase - Error: {e}")
        return ""
    rag_content_str = "\n".join([c.payload["original_text"] for c in rag_content])

    return rag_content_str
