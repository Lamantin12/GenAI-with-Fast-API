# Examples 6-12, 6-13 and 6-14: WebSocket connection manager and plain-text token streams.
# 6-14's mode="sse" flag is left out: this app has no SSE endpoint, so tokens go out raw.
import asyncio
import os
from collections.abc import AsyncGenerator

from dotenv import load_dotenv
from fastapi.websockets import WebSocket, WebSocketState
from huggingface_hub import AsyncInferenceClient
from openai import AsyncOpenAI

load_dotenv()


# 6-12
class WSConnectionManager:
    def __init__(self) -> None:
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.active_connections.append(websocket)

    async def disconnect(self, websocket: WebSocket) -> None:
        self.active_connections.remove(websocket)
        # the book closes unconditionally, which raises when the client already hung up
        if websocket.client_state == WebSocketState.CONNECTED:
            await websocket.close()

    @staticmethod
    async def receive(websocket: WebSocket) -> str:
        return await websocket.receive_text()

    @staticmethod
    async def send(message: str | bytes | list | dict, websocket: WebSocket) -> None:
        if isinstance(message, str):
            await websocket.send_text(message)
        elif isinstance(message, bytes):
            await websocket.send_bytes(message)
        else:
            await websocket.send_json(message)

    # 6-13: send to every open connection (group chat, alerts); no endpoint uses it yet
    async def broadcast(self, message: str | bytes | list | dict) -> None:
        for connection in self.active_connections:
            await self.send(message, connection)


ws_manager = WSConnectionManager()


# 6-14, on the OpenAI-compatible endpoint from .env instead of Azure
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
            if chunk.choices and chunk.choices[0].delta.content is not None:
                yield chunk.choices[0].delta.content
                await asyncio.sleep(0.05)


chat_client = OpenAIChatClient()


# the self-hosted model from ../sse_example/model_server.py, listening on 8080
hf_client = AsyncInferenceClient("http://localhost:8080")


async def hf_chat_stream(prompt: str) -> AsyncGenerator[str, None]:
    stream = await hf_client.text_generation(prompt, stream=True)
    async for token in stream:
        yield token
        await asyncio.sleep(0.05)
