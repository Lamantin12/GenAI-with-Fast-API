# Example 6-7, adapted to Apple Silicon.
# The book runs vLLM in Docker on an NVIDIA GPU; Docker on a Mac cannot reach the GPU.
# This serves TinyLlama on MPS and speaks the same streaming protocol as Hugging Face TGI,
# so the 6-8 client (AsyncInferenceClient) works against it unchanged.
# Run from this folder:
#   uv run uvicorn model_server:app --port 8080
import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from threading import Thread
from typing import Any

import torch
from fastapi import Body, FastAPI
from fastapi.responses import StreamingResponse
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
models: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    models["tokenizer"] = AutoTokenizer.from_pretrained(MODEL_ID)
    models["model"] = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16
    ).to(device)
    yield
    models.clear()


app = FastAPI(lifespan=lifespan)


def generate_stream(prompt: str, max_new_tokens: int) -> Iterator[str]:
    tokenizer, model = models["tokenizer"], models["model"]
    # TinyLlama is a chat model, so wrap the raw prompt in its chat template
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(device)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    Thread(
        target=model.generate,
        kwargs={**inputs, "streamer": streamer, "max_new_tokens": max_new_tokens},
    ).start()
    for text_chunk in streamer:
        # shortcut: the streamer gives text, not token ids or logprobs; fill TGI's
        # required fields with placeholders, use a real TGI/vLLM server if you need them
        token = {"id": 0, "text": text_chunk, "logprob": 0.0, "special": False}
        yield f"data:{json.dumps({'index': 0, 'token': token})}\n\n"


# TGI's endpoint: AsyncInferenceClient("http://localhost:8080") POSTs here
@app.post("/")
def generate_controller(
    inputs: str = Body(), parameters: dict[str, Any] = Body(default={})
) -> StreamingResponse:
    max_new_tokens = parameters.get("max_new_tokens") or 256
    # a sync generator: Starlette iterates it in a threadpool, so the blocking streamer is fine
    return StreamingResponse(
        generate_stream(inputs, max_new_tokens), media_type="text/event-stream"
    )
