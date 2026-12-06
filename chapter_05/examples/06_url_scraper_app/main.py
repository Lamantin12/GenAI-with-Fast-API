# Run from this folder:
#   uv run fastapi dev main.py
#   uv run streamlit run client.py
from contextlib import asynccontextmanager

from fastapi import Body, Depends, FastAPI, Request

from dependencies import get_urls_content
from models import generate_text, load_text_model
from schemas import TextModelRequest, TextModelResponse

# shortcut: TinyLlama's context is 2048 tokens, so scraped pages are cut to ~1000 tokens
MAX_URLS_CONTENT_CHARS = 4000

models = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    models["text"] = load_text_model()
    yield
    models.clear()


app = FastAPI(lifespan=lifespan)


@app.post("/generate/text", response_model_exclude_defaults=True)
async def serve_text_to_text_controller(
    request: Request,
    body: TextModelRequest = Body(...),
    urls_content: str = Depends(get_urls_content),
) -> TextModelResponse:
    prompt = body.prompt + " " + urls_content[:MAX_URLS_CONTENT_CHARS]
    # Local inference is compute-bound, so this blocks the event loop while it runs (see 05)
    output = generate_text(models["text"], prompt, body.temperature)
    return TextModelResponse(content=output, ip=request.client.host)
