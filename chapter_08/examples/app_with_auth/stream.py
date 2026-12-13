# The model behind 7-15 and 7-16: the chapter 6 client (chapter_06/examples/ws_example/stream.py),
# on the OpenAI-compatible endpoint from .env.
import os
from collections.abc import AsyncGenerator

from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()


class OpenAIChatClient:
    def __init__(self) -> None:
        self.aclient = AsyncOpenAI(
            api_key=os.environ["OPENAI_API__KEY"], base_url=os.environ["OPENAI_API__BASE"]
        )
        self.model = os.environ["OPENAI_API__MODEL"]

    async def chat_stream(self, prompt: str) -> AsyncGenerator[str]:
        stream = await self.aclient.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=self.model,
            stream=True,
        )
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content is not None:
                yield chunk.choices[0].delta.content


chat_client = OpenAIChatClient()
