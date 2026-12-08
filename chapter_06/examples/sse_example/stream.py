# Examples 6-2 and 6-8: two token sources, both framed as SSE.
# 6-2 uses the OpenAI-compatible endpoint from .env instead of the book's Azure client.
# 6-8 streams from the self-hosted model in model_server.py.
import asyncio
import os
from collections.abc import AsyncGenerator

from dotenv import load_dotenv
from huggingface_hub import AsyncInferenceClient
from openai import AsyncOpenAI

load_dotenv()


def to_sse(content: str) -> str:
    # a raw "\n" would end the SSE field early; one data: line per line keeps it
    return "".join(f"data: {line}\n" for line in content.split("\n")) + "\n"


class OpenAIChatClient:
    def __init__(self) -> None:
        self.aclient = AsyncOpenAI(
            api_key=os.environ["OPENAI_API__KEY"], base_url=os.environ["OPENAI_API__BASE"]
        )
        self.model = os.environ["OPENAI_API__MODEL"]

    async def chat_stream(self, prompt: str) -> AsyncGenerator[str, None]:
        stream = await self.aclient.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=self.model,
            stream=True,
        )
        async for chunk in stream:
            if not chunk.choices:
                continue
            yield to_sse(chunk.choices[0].delta.content or "")
            await asyncio.sleep(0.05)

        yield "data: [DONE]\n\n"


chat_client = OpenAIChatClient()


# 6-8: model_server.py listens on 8080
hf_client = AsyncInferenceClient("http://localhost:8080")


async def hf_chat_stream(prompt: str) -> AsyncGenerator[str, None]:
    stream = await hf_client.text_generation(prompt, stream=True)
    async for token in stream:
        yield to_sse(token)
        await asyncio.sleep(0.05)

    yield "data: [DONE]\n\n"
