# Run from this folder (files are saved to ./uploads):
#   docker run -p 6333:6333 -v $(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant
#   sh vllm_server.sh
#   uv run fastapi dev main.py
#   uv run streamlit run client.py
from typing import Annotated

from fastapi import (
    BackgroundTasks,
    Body,
    Depends,
    FastAPI,
    File,
    HTTPException,
    Request,
    UploadFile,
    status,
)

from dependencies import get_rag_content, get_urls_content
from models import generate_text
from rag import pdf_text_extractor, vector_service
from schemas import TextModelRequest, TextModelResponse
from upload import save_file

# shortcut: TinyLlama's context is 2048 tokens, so scraped pages are cut to ~1000 tokens
MAX_URLS_CONTENT_CHARS = 4000

# No lifespan: the model now lives in the vLLM server, not in this process
app = FastAPI()


@app.post("/upload")
async def file_upload_controller(
    file: Annotated[UploadFile, File(description="A file read as UploadFile")],
    bg_text_processor: BackgroundTasks,
):
    if file.content_type != "application/pdf":
        raise HTTPException(
            detail="Only uploading PDF documents are supported",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    try:
        filepath = await save_file(file)
        # Run after the response is sent, in order: PDF -> .txt, then .txt -> vector DB
        bg_text_processor.add_task(pdf_text_extractor, filepath)
        bg_text_processor.add_task(
            vector_service.store_file_content_in_db,
            filepath.replace("pdf", "txt"),
            512,
            "knowledgebase",
            768,
        )

    except Exception as e:
        raise HTTPException(
            detail=f"An error occurred while saving file - Error: {e}",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )
    return {"filename": file.filename, "message": "File uploaded successfully"}


@app.post("/generate/text", response_model_exclude_defaults=True)
async def serve_text_to_text_controller(
    request: Request,
    body: TextModelRequest = Body(...),
    urls_content: str = Depends(get_urls_content),
    rag_content: str = Depends(get_rag_content),
) -> TextModelResponse:
    prompt = body.prompt + " " + urls_content[:MAX_URLS_CONTENT_CHARS] + "\n" + rag_content
    # Inference is now a network call to vLLM, so awaiting it doesn't block the event loop
    output = await generate_text(prompt, body.temperature)
    return TextModelResponse(content=output, ip=request.client.host)
