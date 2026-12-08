# Examples 6-3, 6-5, 6-6 and 6-9: SSE endpoints (GET and POST), static client page, dev CORS.
# Run from this folder:
#   uv run uvicorn model_server:app --port 8080   (only for the /local endpoint, see 6-7/6-8)
#   uv run fastapi dev main.py
# then open http://localhost:8000/pages/client-sse.html
from pathlib import Path
from typing import Annotated

from fastapi import Body, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from stream import chat_client, hf_chat_stream

app = FastAPI()

# 6-6: development only. Lets the page work when opened as a file:// URL too.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 6-5: serve the client from the same origin, so CORS never comes up
app.mount("/pages", StaticFiles(directory=Path(__file__).parent / "pages"), name="pages")


# 6-3
@app.get("/generate/text/stream/openai")
async def serve_openai_stream_controller(prompt: str) -> StreamingResponse:
    return StreamingResponse(chat_client.chat_stream(prompt), media_type="text/event-stream")


# 6-8: needs model_server.py running on 8080
@app.get("/generate/text/stream/local")
async def serve_local_stream_controller(prompt: str) -> StreamingResponse:
    return StreamingResponse(hf_chat_stream(prompt), media_type="text/event-stream")


# 6-9: POST puts the prompt in the body, so no URL length limit, but EventSource can't call it
@app.post("/generate/text/stream/openai")
async def serve_openai_stream_post_controller(
    prompt: Annotated[str, Body(embed=True)],
) -> StreamingResponse:
    return StreamingResponse(chat_client.chat_stream(prompt), media_type="text/event-stream")


@app.post("/generate/text/stream/local")
async def serve_local_stream_post_controller(
    prompt: Annotated[str, Body(embed=True)],
) -> StreamingResponse:
    return StreamingResponse(hf_chat_stream(prompt), media_type="text/event-stream")
