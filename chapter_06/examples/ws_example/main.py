# Example 6-15: WebSocket endpoints, one per model, plus the 6-16 client page.
# Run from this folder:
#   (cd ../sse_example && uv run uvicorn model_server:app --port 8080)   only for /local
#   uv run fastapi dev main.py
# then open http://localhost:8000/pages/client-ws.html
from collections.abc import AsyncGenerator, Callable
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.websockets import WebSocket, WebSocketDisconnect, WebSocketState
from loguru import logger

from stream import chat_client, hf_chat_stream, ws_manager

app = FastAPI()

# same origin as the WebSocket, so no CORS middleware is needed
app.mount("/pages", StaticFiles(directory=Path(__file__).parent / "pages"), name="pages")


async def serve_websocket(
    websocket: WebSocket, chat_stream: Callable[[str], AsyncGenerator[str, None]]
) -> None:
    logger.info("Connecting to client....")
    await ws_manager.connect(websocket)
    try:
        # one connection, many prompts: loop until the client goes away
        while True:
            prompt = await ws_manager.receive(websocket)
            async for chunk in chat_stream(prompt):
                await ws_manager.send(chunk, websocket)
    except WebSocketDisconnect:
        logger.info("Client disconnected")
    except Exception as e:
        logger.error(f"Error with the WebSocket connection: {e}")
        # the book forgets the websocket argument here
        if websocket.client_state == WebSocketState.CONNECTED:
            await ws_manager.send("An internal server error has occurred", websocket)
    finally:
        await ws_manager.disconnect(websocket)


@app.websocket("/generate/text/streams/openai")
async def openai_websocket_endpoint(websocket: WebSocket) -> None:
    await serve_websocket(websocket, chat_client.chat_stream)


@app.websocket("/generate/text/streams/local")
async def local_websocket_endpoint(websocket: WebSocket) -> None:
    await serve_websocket(websocket, hf_chat_stream)
