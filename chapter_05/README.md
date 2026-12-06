# Chapter 5 — Achieving Concurrency in AI Workloads

`pp. 149–208` · *Building Generative AI Services with FastAPI* · Alireza Parandeh, O'Reilly 2025

Async fixes waiting, not computing. Self-hosted inference is neither I/O-bound nor compute-bound
but **memory-bound**, and the ceiling on a self-hosted LLM service is GPU memory rather than
Python's concurrency model. Everything else in the chapter follows from that.

## What the chapter argues

Blocking comes in two kinds, and the fix differs:

- **I/O-bound** — waiting on a disk, a network, a database, a user. Async and threads both help,
  because the process has nothing to do while it waits and can go do something else.
- **Compute-bound** — the CPU or GPU is saturated. Async and threads help with neither, because
  the process is genuinely busy. Only multiprocessing or a different machine helps.

Model inference is the second kind, so no amount of `async def` makes it faster. The chapter's
resolution is to move inference out of the FastAPI process entirely, at which point it becomes a
network call and therefore I/O-bound, and async does apply again.

The one exception, stated on p. 155: if you call a provider's API, inference was always
I/O-bound for you. Someone else owns the compute problem.

## Concurrency, parallelism, and the GIL

Concurrency means overlapping task timelines. Parallelism means genuinely simultaneous
execution, and it is a **subset** of concurrency, not an alternative to it.

Python's GIL lets one thread hold the interpreter at a time, so multithreading in Python is
concurrent and not parallel. It exists to keep memory management simple and threads safe from
race conditions on shared state. Only multiprocessing gives real parallelism, and processes have
isolated memory, which is precisely why **you cannot share a loaded model between FastAPI
workers**. Threads share memory but cannot run in parallel; processes run in parallel but cannot
share memory. That trade is the whole problem.

The chapter's fast-food analogy is the clearest version: one owner taking orders and flipping
burgers by switching between them is concurrency; several staff each doing one job is
parallelism.

| strategy | cores / threads | good for | costs |
| -------- | --------------- | -------- | ----- |
| **Synchronous** | one core, one thread | single-user or rarely-used services | cannot serve concurrent users at all |
| **Async IO** | one core, one thread, event loop | I/O-bound work | harder to debug; needs async-capable libraries throughout; one sync call ruins it |
| **Multithreading** | one core, many threads, OS-scheduled | I/O-bound work | deadlocks, race conditions, starvation; thread creation is not free |
| **Multiprocessing** | many cores, isolated memory | compute-bound work | inter-process communication, hard to keep in sync, expensive to spawn |

Async beats threads for I/O because a thread must acquire the GIL before executing any
bytecode, and switching between threads costs more than switching at an `await`.

## The measurement

```python
# Examples 5-1 and 5-2, trimmed
def task():                          # sync
    time.sleep(5)
for _ in range(3):
    task()                           # 15.014 s

async def task():                    # async
    await asyncio.sleep(5)
async def spawn_tasks():
    await asyncio.gather(task(), task(), task())
asyncio.run(spawn_tasks())           # 5.006 s
```

**15.014 s against 5.006 s**, on one thread and one core. No task ran faster. Their waits
stopped queueing behind each other.

A coroutine is a function that can hand control back without losing its state, which is what
makes that work. Calling `async def` runs nothing and returns a coroutine object; the body
executes only under `await` or `asyncio.run()`. Coroutines were built out of generators before
Python 3.5 made them native, and the event loop is the `while True` that dispatches whichever
one is ready.

## Where FastAPI runs your handler

FastAPI creates its thread pool at startup so thread creation is not paid per request, then
routes work by keyword:

```python
# Example 5-5
@app.get("/block")
async def block_server_controller():          # WORST
    sync_client.chat.completions.create(...)  # blocks the event loop for everyone

@app.get("/slow")
def slow_text_generator():                    # acceptable
    sync_client.chat.completions.create(...)  # sync handler → thread pool, loop survives

@app.get("/fast")
async def fast_text_generator():              # best
    await async_client.chat.completions.create(...)
```

`/block` is worse than `/slow`, which is the counterintuitive part worth remembering. Declaring
a handler `async def` is a **promise** that everything inside it is awaitable, and FastAPI takes
you at your word: it stops sending the work to the thread pool, so a blocking call there freezes
every concurrent request on that worker. A plain `def` would have kept the safety net.

The rule that follows: use `def` unless the whole path is awaitable, and switch to `async def`
only once it genuinely is.

Async pitfalls the chapter lists, worth reading as a pre-flight check:

- `await` outside `async def` is a `SyntaxError`; a forgotten `await` silently produces a
  coroutine object that never runs.
- Mixing sync and async cancels the benefit and is invisible until you profile. `requests`
  inside an async handler is the canonical example.
- Nested async context managers (`aiohttp` needs a session *and* a response) get confusing fast.
- Unclosed connections and unbounded `gather` calls leak memory; an unbounded fan-out can freeze
  the machine.
- Execution order is not source order, so debugging is harder.
- Race conditions and deadlocks still exist once tasks share state.

Its parting advice: write the synchronous version first, migrate once the logic is settled.

To find out whether a library qualifies, grep its docs or source for `async`/`await`, or `await`
a call and see whether it raises `TypeError`. A library with no async implementation cannot be
made async in place. Swap the tool, or push the call to a thread or process pool executor.

Concurrent calls to an external API also need throttling. The chapter's recommendation is
exponential backoff, growing the delay as rate-limit errors come back, with the `stamina`
package as an off-the-shelf implementation.

## Project one: talk to the web

Extract URLs from the prompt with a regex, fetch them concurrently, parse out the text, append it
to the prompt.

```python
# Example 5-6, trimmed — scraper.py
async def fetch(session: aiohttp.ClientSession, url: str) -> str:
    async with session.get(url) as response:
        return parse_inner_text(await response.text())

async def fetch_all(urls: list[str]) -> str:
    async with aiohttp.ClientSession() as session:
        results = await asyncio.gather(
            *[fetch(session, url) for url in urls], return_exceptions=True
        )
    success = [r for r in results if isinstance(r, str)]
    if len(results) != len(success):
        logger.warning("Some URLs could not be fetched")
    return " ".join(success)
```

`return_exceptions=True` is what stops one dead URL from killing the whole gather; the results
list then holds exception objects alongside strings, which is why the filter is an `isinstance`
check rather than a truthiness test.

The scraper reaches the handler as a dependency, which keeps the controller unchanged:

```python
# Example 5-7 — dependencies.py + main.py
async def get_urls_content(body: TextModelRequest = Body(...)) -> str:
    urls = extract_urls(body.prompt)
    if urls:
        try:
            return await fetch_all(urls)
        except Exception as e:
            logger.warning(f"Failed to fetch one or several URLs - Error: {e}")
    return ""

@app.post("/generate/text", response_model_exclude_defaults=True)
async def serve_text_to_text_controller(
    request: Request,
    body: TextModelRequest = Body(...),
    urls_content: str = Depends(get_urls_content),
) -> TextModelResponse:
    prompt = body.prompt + " " + urls_content
    ...
```

A dependency can read the request body, which is the trick that makes this work: `get_urls_content`
declares `body: TextModelRequest = Body(...)` and FastAPI hands it the same parsed body the
handler gets. The exception handling lives in the dependency, so a fetch failure degrades to an
unaugmented prompt instead of a 500.

The parser assumes Wikipedia (`div id="bodyContent"`). `soup.get_text()` works anywhere but
drags in navigation and footer noise that confuses the model. Real scraping needs a headless
browser for server-rendered pages, and will meet IP blocking and CAPTCHAs.

## Project two: talk to documents (RAG)

RAG grounds answers in your own data without fine-tuning. Five stages:

1. **Extract** documents from the filesystem into memory.
2. **Transform** — clean, split, and embed each chunk into a vector.
3. **Store** vectors plus metadata (source, original text) in a vector database.
4. **Retrieve** by embedding the user's query and running a similarity search.
5. **Generate** with the retrieved chunks prepended to the prompt.

**Upload.** `UploadFile` streams in chunks so a large PDF does not sit in memory whole:

```python
# Example 5-8, trimmed — upload.py
DEFAULT_CHUNK_SIZE = 1024 * 1024 * 50            # 50 MB per read

async def save_file(file: UploadFile) -> str:
    await makedirs("uploads", exist_ok=True)
    filepath = os.path.join("uploads", file.filename)
    async with aiofiles.open(filepath, "wb") as f:
        while chunk := await file.read(DEFAULT_CHUNK_SIZE):
            await f.write(chunk)
    return filepath
```

`aiofiles` because `open()` blocks. Cap the upload size, or a user hands you an OOM.

**Extract.** `pypdf` has no async implementation, so `pdf_text_extractor` is a plain `def` and
must never be called from an async function directly. This is the concrete case for background
tasks a few paragraphs down.

**Transform.** An async generator streams the text file so a slow read can suspend between
chunks:

```python
# Example 5-10, trimmed — rag/transform.py
embedder = AutoModel.from_pretrained(
    "jinaai/jina-embeddings-v2-base-en", trust_remote_code=True
)

async def load(filepath: str, chunk_size: int) -> AsyncGenerator[str, Any]:
    async with aiofiles.open(filepath, "r", encoding="utf-8") as f:
        while chunk := await f.read(chunk_size):
            yield chunk

def clean(text: str) -> str: ...
def embed(text: str) -> list[float]:
    return embedder.encode(text).tolist()
```

`yield` inside `async def` makes an async generator, consumed with `async for`. The Jina base
embedder is chosen because it matches OpenAI's `text-embedding-ada-002`, and it produces
**768-dimensional** vectors, which the collection has to be told about.

`embed()` is a model call: synchronous and compute-bound. Awaiting nothing, it blocks the loop
for its whole duration. Push it off:

```python
embedding_vector = await asyncio.to_thread(embed, clean(chunk))
```

**Store.** The repository pattern over `AsyncQdrantClient`:

```python
# Example 5-11, trimmed — with create_collection made idempotent
class VectorRepository:
    def __init__(self, host: str = "localhost", port: int = 6333) -> None:
        self.db_client = AsyncQdrantClient(host=host, port=port)

    async def create_collection(self, collection_name: str, size: int) -> bool:
        response = await self.db_client.get_collections()
        if any(c.name == collection_name for c in response.collections):
            return True                    # already there — leave it alone
        return await self.db_client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=size, distance=models.Distance.COSINE
            ),
        )

    async def search(self, collection_name, query_vector, retrieval_limit,
                     score_threshold) -> list[ScoredPoint]:
        response = await self.db_client.query_points(...)
        return response.points
```

**The collection must survive re-uploads.** `store_file_content_in_db` calls
`create_collection` on every upload, so if that method deletes and recreates an existing
collection, document two silently erases document one. Return early when it exists.

Metadata is not optional: **embedding is irreversible**, so the original text has to be stored
alongside its vector or the retrieval step has nothing to put in the prompt.

**Semantic search** is cosine similarity — a normalised dot product returning −1 to 1. 1 means
aligned meaning, 0 means unrelated, −1 means opposed. Results come back ranked, and ranking
matters because models attend more to what appears early in a prompt.

**Background tasks** tie it together. The handler responds immediately and the slow work runs
after:

```python
# Example 5-13, trimmed
@app.post("/upload")
async def file_upload_controller(
    file: Annotated[UploadFile, File(...)], bg_text_processor: BackgroundTasks
):
    filepath = await save_file(file)
    bg_text_processor.add_task(pdf_text_extractor, filepath)          # sync → thread pool
    bg_text_processor.add_task(                                       # async → event loop
        vector_service.store_file_content_in_db,
        filepath.replace("pdf", "txt"), 512, "knowledgebase", 768,
    )
    return {"filename": file.filename, "message": "File uploaded successfully"}
```

Tasks run **in order**, **after** the response is sent. The sync `pdf_text_extractor` goes to
the internal thread pool; the async one runs on the event loop. Two chunk sizes are in play and
they are unrelated: 50 MB for reading the upload off the wire, **512 characters** for the RAG
chunks that become vectors.

Retrieval is another dependency:

```python
# Example 5-14
async def get_rag_content(body: TextModelRequest = Body(...)) -> str:
    rag_content = await vector_service.search(
        "knowledgebase", embed(body.prompt), 3, 0.7   # top 3, cosine ≥ 0.7
    )
    return "\n".join(c.payload["original_text"] for c in rag_content)
```

The same `embed` caveat applies here — it is a synchronous model call inside an async
dependency, so wrap it in `asyncio.to_thread`.

Limitations the chapter admits: chunking can split words mid-token and wreck retrieval;
augmented prompts can overflow the context window; retrieval can miss; results may not be
relevance-ordered; and the model can still hallucinate on top of correct context.

## Why inference is memory-bound

The path when self-hosting on a GPU: weights load from disk to RAM (I/O-bound), CPU moves them
to GPU high-bandwidth memory (memory-bound), then inference runs (compute-bound). For large
models the middle step dominates. **It takes longer to load 1 MB into the GPU's compute cores
than for those cores to process 1 MB.** GPU cores sit underutilised while memory bandwidth is
spent on parameters instead of inputs.

The arithmetic that makes this concrete, and the sharpest fact in the book:

| | |
| --- | --- |
| Model | 13B parameters |
| KV cache | ~**1 MB of state per token** in the sequence |
| GPU | A100, 40 GB |
| Weights | **26 GB** |
| Left for KV cache | ~14 GB → about **14K tokens** |
| At 2048 tokens per sequence | about **7 concurrent requests** |

Seven. And that is an upper bound before intermediate computations. Batch size and context
window trade directly against each other: a longer window means fewer concurrent users, and vice
versa.

## Externalising inference

Move the model to a specialised server and the FastAPI call becomes I/O.

```bash
# Example 5-15 — 4× 16 GB NVIDIA T4, Linux only
python -m vllm.entrypoints.openai.api_server \
  --model "TinyLlama/TinyLlama-1.1B-Chat-v1.0" \
  --dtype float16 \
  --tensor-parallel-size 4 \
  --api-key "your_secret_token"
```

vLLM starts its own FastAPI server speaking the OpenAI API, so the client side is ordinary:

```python
# Example 5-16, corrected — models.py
async def generate_text(prompt: str, temperature: float = 0.7) -> str:
    data = {"model": MODEL, "temperature": temperature, "messages": [...]}
    headers = {"Authorization": f"Bearer {os.environ['VLLM_API_KEY']}"}
    async with aiohttp.ClientSession() as session:
        async with session.post(
            "http://localhost:8001/v1/chat/completions", json=data, headers=headers
        ) as response:
            predictions = await response.json()
    return predictions["choices"][0]["message"]["content"]
```

Both the session and the response need `async with`. The OpenAI-compatible path is
`/v1/chat/completions`, and vLLM defaults to port 8000, which is also FastAPI's — move one of
them or nothing starts. `float16` for GPU, `bfloat16` for CPU.

The lifespan then goes away, because the process no longer holds weights, and the handler
becomes `async def` for real.

vLLM's four optimisations:

- **Continuous batching.** Static batching waits for a fixed number of requests and holds them
  all until the longest finishes, wasting GPU time on every shorter sequence. Continuous
  batching sizes the batch by demand and slots new requests in as others complete. Chat prompts
  and completions are never fixed-length, so static batching is the wrong shape for this
  workload.
- **Paged attention.** The KV cache splits into fixed-size pages with a block table mapping
  logical to physical blocks, exactly like OS virtual memory. Only the pages needed for the
  current sequence load, which kills fragmentation. For a 13B model the cache can reach 40 GB,
  so this is not a micro-optimisation.
- **Tensor parallelism** across GPUs, and Ray Serve underneath for more than one machine.
- **Streaming outputs**, which chapter 6 builds on.

Anyscale's benchmark, quoted on p. 204: paged attention plus continuous batching cut latency
**4×** and raised throughput **up to 23×**.

Alternatives named: NVIDIA Triton, Ray Serve, Hugging Face Inference, OpenLLM. Model-side
compression gets its own box — quantization, pruning, distillation, fine-tuning a small model —
plus fast attention and KV caching. Chapter 10 covers them.

**Latency** is time to first response for one request; **throughput** is requests or tokens per
unit time. Bigger models buy quality and pay in both.

## Long-running tasks

```python
# Example 5-18
async def batch_generate_image(prompt: str, count: int) -> None:
    images = generate_images(prompt, count)
    for i, image in enumerate(images):
        async with aiofiles.open(f"output_{i}.png", mode="wb") as f:
            await f.write(image)

@app.get("/generate/image/background")
def serve_image_model_background_controller(
    background_tasks: BackgroundTasks, prompt: str, count: int
):
    background_tasks.add_task(batch_generate_image, prompt, count)
    return {"message": "Task is being processed in the background"}
```

**Background tasks run on the same event loop and give concurrency, not parallelism.** Put
CPU-bound inference in one and it blocks the loop just as thoroughly as it would in the handler;
the only thing "background" bought you is that the response was already sent. Non-async
background tasks do go to the thread pool. So this pattern is correct exactly when the task is
awaitable I/O or a call to an external model server, which is why the example calls out to Ray
Serve rather than generating locally.

Results reach the user by polling an endpoint, by a live connection (chapter 6), or by writing
to storage the client fetches directly.

The honest limits: no retries, no exception handling, no scaling. Celery for queuing, Redis for
caching, RabbitMQ for messaging when it outgrows this.

## For this repo

No `examples/` yet. Build order:

1. **`scraper.py` + `dependencies.py`** — the async scraper and `get_urls_content`. Cheapest win
   and it needs no infrastructure.
2. **`upload.py`** — `save_file` with `aiofiles`, plus a size cap the book leaves out.
3. **Qdrant in Docker** — `docker run -p 6333:6333 -p 6334:6334 -v $(pwd)/qdrant_storage:/qdrant/storage:z qdrant/qdrant`.
4. **`rag/`** — `extractor.py`, `transform.py`, `repository.py`, `service.py`. Two departures
   from the book: `create_collection` returns early when the collection exists, and every
   `embed()` call goes through `asyncio.to_thread`.
5. **Wire retrieval into the text handler** as a second dependency alongside the scraper.

`VectorService(VectorRepository)` in the book subclasses the repository, welding two layers that
chapter 2 separates. Compose instead — `VectorService` holding a `VectorRepository` — which keeps
the service swappable against a different store later.

vLLM is Linux plus NVIDIA only, so on this machine it stays theory. The BentoML path from
chapter 3 (`chapter_03/examples/bento.py`) is the runnable version of the same idea, and its
process-per-request model addresses the same limitation.

Ruff's `ASYNC` rules are already enabled in `pyproject.toml`. They catch a blocking call inside
an `async def`, which is the single most expensive mistake in this chapter.

---

*Study notes from* **Building Generative AI Services with FastAPI** *by Alireza Parandeh
(O'Reilly, 2025) — summarised for personal reference, with short cited excerpts. All ideas and
examples are the author's; see [Attribution](../README.md#attribution). Buy the book:
<https://buildinggenai.com>*
