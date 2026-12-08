# Chapter 6 — Real-Time Communication with Generative Models

`pp. 209–246` · *Building Generative AI Services with FastAPI* · Alireza Parandeh, O'Reilly 2025

An autoregressive model produces one token at a time, so the tokens exist long before the
response does. Streaming means forwarding them as they appear instead of buffering the whole
generation. SSE is the right default; WebSocket earns its cost only when the client also needs
to send.

## What the chapter argues

HTTP request-response is stateless and fine until the response takes minutes to produce. Then
the user waits, and is finally hit with a wall of text at once. Streaming turns the same
generation into something readable as it happens.

The cost is real and the chapter names it: exception handling changes shape, disconnects cause
data loss and state drift between client and server, reconnection logic is yours to write, and
many concurrent open connections are expensive to hold. Some models and APIs cannot stream at
all. It is a feature to choose deliberately, not to add everywhere.

The four real-time patterns are a ladder of increasing capability and cost, and the answer for
LLM output is almost always the third rung.

## The four mechanisms

**Short polling.** The client asks at fixed intervals. Shorter interval, closer to real-time,
more traffic. The server answers "nothing yet" most of the time. Genuinely useful for batch
jobs: submit, get a job id, poll for status. Cache the status check and rate-limit it.

**Long polling.** The server holds the request open until it has something to say, then answers
and closes; the client immediately opens another. One message per request-response cycle. Fewer
requests than short polling, but the server still holds unfulfilled requests, and concurrent
open requests from one client can deliver messages out of order.

**Server-sent events.** One persistent, unidirectional connection, server to client, over
ordinary HTTP. The client sends `Accept: text/event-stream`; the server answers `200` with
`Content-Type: text/event-stream` and then pushes events down the same connection. The browser's
`EventSource` interface handles it, including **automatic reconnection** and event IDs to resume
an interrupted stream, neither of which long polling has. The server can suggest the reconnect
delay with a `retry:` field in milliseconds.

ChatGPT uses SSE.

**WebSocket.** Persistent and **bidirectional**, over a single TCP connection after an HTTP
upgrade handshake. It leaves HTTP behind entirely once connected, which makes it faster (less
protocol overhead, lower in the stack) and stateful, which makes scaling harder.

| | HTTP | short poll | long poll | SSE | WebSocket |
| --- | ---- | ---------- | --------- | --- | --------- |
| Direction | request-response | request-response | request-response | server → client | both ways |
| Connection | per request | per request | held until data | persistent | persistent |
| Protocol | HTTP | HTTP | HTTP | HTTP | TCP after upgrade |
| Reconnect | n/a | n/a | manual | **built in** | manual |
| Binary | yes | yes | yes | no, text | yes |
| Use for | REST | job status | notifications | **LLM output, live feeds** | voice, transcription, collaboration |

Do not confuse WebSocket with **webhook**: a webhook is server-to-server, non-persistent, and
has no handshake. One server tells another where to POST when an event happens.

## The WebSocket handshake and lifecycle

```http
GET ws://localhost:8000/generate/text/stream HTTP/1.1
Origin: http://localhost:3000
Connection: Upgrade
Upgrade: websocket
Sec-WebSocket-Key: 8WnhvZTK66EVvhDG++RD0w==
Sec-WebSocket-Protocol: html-chat, text-chat
Sec-WebSocket-Version: 13
```

`Sec-WebSocket-Key` is a random 16-byte base64 string proving the server speaks the protocol.
`Sec-WebSocket-Protocol` negotiates a subprotocol, which regulates what gets exchanged.

Lifecycle: `CONNECTING` → `OPEN` → `CLOSING` (one side sends a close frame) → `CLOSED` (the other
answers with one).

**Use `wss://` in production.** `ws://` is unencrypted and visible to any intermediary, and old
proxies that do not know the protocol see strange headers and drop the connection. `wss://` runs
over TLS, so proxies pass the encrypted packets through untouched.

Frames carry a fixed header, an extended payload length when it exceeds 125 bytes, a **masking
key** (client-to-server only, defending against cache poisoning and cross-protocol attacks), and
the payload. Text frames are UTF-8, binary frames are anything, and long messages fragment
across frames. Control frames handle the rest: ping/pong to check liveness, close to end
cleanly.

Handshakes cost resources, so authenticate before accepting a connection.

## SSE, server side

Turn the provider's stream into a generator, then hand the generator to `StreamingResponse`:

```python
# Example 6-2, trimmed — stream.py
class AzureOpenAIChatClient:
    def __init__(self):
        self.aclient = AsyncAzureOpenAI(...)

    async def chat_stream(self, prompt: str, model: str = "gpt-3.5-turbo"
                          ) -> AsyncGenerator[str, None]:
        stream = await self.aclient.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=model,
            stream=True,                 # returns an async generator, not a response
        )
        async for chunk in stream:
            yield f"data: {chunk.choices[0].delta.content or ''}\n\n"
            await asyncio.sleep(0.05)    # throttle: back-pressure relief for the client
        yield "data: [DONE]\n\n"
```

```python
# Example 6-3 — main.py
@app.get("/generate/text/stream")
async def serve_text_to_text_stream_controller(prompt: str) -> StreamingResponse:
    return StreamingResponse(
        azure_chat_client.chat_stream(prompt), media_type="text/event-stream"
    )
```

Three details carry the whole protocol:

- **`data: ` prefix and `\n\n` terminator** on every chunk. That framing is what `EventSource`
  parses; without it the browser sees nothing.
- **`media_type="text/event-stream"`**, or the browser treats the response as an ordinary body.
- **A sentinel to end on.** `[DONE]` tells the client to close, because SSE has no end-of-stream
  signal of its own and `EventSource` would otherwise reconnect forever.

The `asyncio.sleep(0.05)` between chunks is deliberate throttling. With an async client the
generation can outrun the browser and arrive as one block anyway.

## SSE, client side

```javascript
// Example 6-4, trimmed — pages/client-sse.html
const source = new EventSource(url);
source.addEventListener('open',    () => console.log('Connection was opened'));
source.addEventListener('message', (e) => {
    if (e.data === '[DONE]') { source.close(); return; }
    container.textContent += e.data;
});
source.addEventListener('error',   (e) => { console.error(e); source.close(); });
```

That is the entire client. Reconnection, event IDs, and retry delay come with the interface.

**Serve the HTML from the same origin** and CORS never comes up:

```python
# Example 6-5
app.mount("/pages", StaticFiles(directory="pages"), name="pages")
```

Opening the file directly instead means the browser blocks the request on a failed CORS preflight
and nothing visibly happens. The development escape hatch:

```python
# Example 6-6 — development only
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)
```

`allow_origins=["*"]` with `allow_credentials=True` is a development setting. Name real origins,
methods, and headers in production. Streamlit sidesteps CORS entirely because its requests leave
from its own server, not the browser, which is why chapter 3's client never hit this.

## Streaming a self-hosted model

`transformers` ships a `TextStreamer`, but the chapter's advice is to put a real inference server
behind it instead:

```bash
# Example 6-7
docker run --runtime nvidia --gpus all \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  --env "HUGGING_FACE_HUB_TOKEN=<secret>" \
  -p 8080:8000 --ipc=host \
  vllm/vllm-openai:latest --model mistralai/Mistral-7B-v0.1
```

The volume mount stops the weights re-downloading on every run, and `--ipc=host` gives the
container access to host shared memory. Then:

```python
# Example 6-8
client = AsyncInferenceClient("http://localhost:8080")

async def chat_stream(prompt: str) -> AsyncGenerator[str, None]:
    stream = await client.text_generation(prompt, stream=True)
    async for token in stream:
        yield token
        await asyncio.sleep(0.05)
```

Same generator shape, different source. The endpoint never changes.

## SSE over POST, and why you might need it

`EventSource` only speaks GET. GET has no body, so the prompt travels in the query string, which
runs into URL length limits and means **the server has to own the conversation history** — you
cannot send it with the request.

Working around it costs the `EventSource` interface entirely:

```javascript
// Example 6-10, trimmed
const response = await fetch(url, {
    method: "POST", cache: "no-cache", keepalive: true,
    headers: {"Content-Type": "application/json", "Accept": "text/event-stream"},
    body: JSON.stringify({prompt: message}),
});
const reader = response.body.getReader();
const decoder = new TextDecoder();
while (true) {
    const {value, done} = await reader.read();
    if (done) break;
    container.textContent += decoder.decode(value);
}
```

Manual reads, manual decoding, and now manual reconnection too:

```javascript
// Example 6-11, trimmed
async function stream(message, maxRetries = 3, initialDelay = 1000, backoffFactor = 2) {
    let delay = initialDelay;
    for (let attempt = 0; attempt < maxRetries; attempt++) {
        try { /* establish connection */ return; }
        catch (error) {
            if (attempt < maxRetries - 1) { await sleep(delay); delay *= backoffFactor; }
            else throw error;
        }
    }
}
```

**The better answer, buried in a sidebar on p. 235:** POST the large payload first, have the
server store it, then open a plain GET SSE connection that reads it. Cookies work for this too.
You keep `EventSource` and lose nothing.

## WebSocket, server side

Connections need tracking, so a manager holds them:

```python
# Examples 6-12 and 6-13, trimmed — stream.py
class WSConnectionManager:
    def __init__(self) -> None:
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.active_connections.append(websocket)

    async def disconnect(self, websocket: WebSocket) -> None:
        self.active_connections.remove(websocket)
        await websocket.close()

    @staticmethod
    async def send(message: str | bytes | list | dict, websocket: WebSocket) -> None:
        if isinstance(message, str):
            await websocket.send_text(message)
        elif isinstance(message, bytes):
            await websocket.send_bytes(message)
        else:
            await websocket.send_json(message)

    async def broadcast(self, message) -> None:
        for connection in self.active_connections:
            await self.send(message, connection)
```

The `active_connections` list is what makes `broadcast` possible: group chat, collaborative
editing, system-wide alerts.

The endpoint is a loop, not a handler:

```python
# Example 6-15 — main.py
@app.websocket("/generate/text/streams")
async def websocket_endpoint(websocket: WebSocket) -> None:
    await ws_manager.connect(websocket)
    try:
        while True:
            prompt = await ws_manager.receive(websocket)
            async for chunk in azure_chat_client.chat_stream(prompt, "ws"):
                await ws_manager.send(chunk, websocket)
                await asyncio.sleep(0.05)
    except WebSocketDisconnect:
        logger.info("Client disconnected")
    except Exception as e:
        logger.error(f"Error with the WebSocket connection: {e}")
        await ws_manager.send("An internal server error has occurred", websocket)
    finally:
        await ws_manager.disconnect(websocket)
```

`while True` is the point: one connection, many prompts and many responses, in any order.
`WebSocketDisconnect` is raised when the client goes away. The `finally` block removes the
connection from the list, and skipping it leaks an entry per disconnect.

The generator needs a mode flag, because SSE framing is wrong on a WebSocket:

```python
# Example 6-14, trimmed
yield (f"data: {content}\n\n" if mode == "sse" else content)
```

## WebSocket exceptions

There are no HTTP status codes on an open socket, so `HTTPException` has nothing to do. Send the
client a message explaining the problem, then close with a status code in the close frame:

| code | meaning |
| ---- | ------- |
| 1000 | normal closure |
| 1001 | client navigated away, or server going down |
| 1002 | protocol violation (unmasked packets, bad payload length) |
| 1003 | unsupported data (expected text, got binary) |
| 1007 | inconsistently encoded data (non-UTF-8 in a text message) |
| 1008 | policy violation; also used to hide the real reason for security |
| 1011 | internal server error |

Full list in RFC 6455 §7.4.

## One endpoint, not many

The chapter's closing design point, and the most transferable thing in it: do not expose a
streaming endpoint per conversation state. That forces the client to switch endpoints mid
conversation and to manage state on both sides, which invites race conditions.

Expose **one** streaming entry point and switch behaviour from headers, body, or query
parameters. The backend already has the database, the other services, and the prompts, so it is
the right place to decide which model and which prompt to use. The client stays dumb.

## For this repo

`examples/` holds the book's originals (6-1 … 6-16, copied verbatim from the companion repo). Build order:

1. **`stream.py`** — a `chat_stream` async generator with the `mode` flag. Point it at the
   OpenAI-compatible base URL already configured in `chapter_02/examples/01_sample_app.py`
   rather than Azure, since the credentials are already there.
2. **`pages/client-sse.html`** plus `app.mount("/pages", StaticFiles(...))`. Same origin, so no
   CORS middleware needed at all.
3. **The SSE GET endpoint**, which is roughly six lines.
4. **`pages/client-ws.html`** and the WebSocket endpoint with `WSConnectionManager`, for the
   comparison rather than because the capstone needs duplex yet.

Decision: **SSE for LLM output.** One direction, one persistent connection, free reconnection,
and every client already supports it. WebSocket waits until there is a speech-to-text feature to
justify it.

Note the promise on p. 221 that a speech-to-text application gets built "later in this chapter".
It does not appear. Chapter 6 streams text only.

---

*Study notes from* **Building Generative AI Services with FastAPI** *by Alireza Parandeh
(O'Reilly, 2025) — summarised for personal reference, with short cited excerpts. All ideas and
examples are the author's; see [Attribution](../README.md#attribution). Buy the book:
<https://buildinggenai.com>*
