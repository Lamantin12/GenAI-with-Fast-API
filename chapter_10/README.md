# Chapter 10 — Optimizing AI Services

`pp. 357–396` · *Building Generative AI Services with FastAPI* · Alireza Parandeh, O'Reilly 2025

Six techniques on two axes. **Performance** — batch APIs, three kinds of caching, quantization.
**Quality** — structured outputs, prompt engineering, fine-tuning. The ordering matters more
than any individual technique: fine-tuning is last because its feedback loop is measured in
hours and everything above it is measured in seconds.

## What the chapter argues

Optimizing means either better output or cheaper and faster output, and the two rarely move
together. The chapter's practical advice is to exhaust the cheap levers first: a cache hit costs
nothing and a well-structured prompt costs one iteration, while fine-tuning costs a dataset, a
training run, an evaluation, and the ability to move to a newer model later.

Its bluntest line is about that last point. Fine-tune and **you cannot take advantage of
improvements in newer models**, which can make the whole exercise a waste of time and money.

## Batch processing

Two ways to stop sending one request per item.

**Fatten the schema.** Ask for a list of results in one call:

```python
# Example 10-1
class BatchDocumentClassification(BaseModel):
    class Category(BaseModel):
        document_id: str
        category: list[str]

    categories: list[Category]
```

**Use a batch API.** Providers run these as background job queues, and the trade is latency for
money: **up to 50% cheaper** with OpenAI, higher rate limits, and a guaranteed completion
window. Right for anything that does not need an answer now — classifying, translating, or
parsing a large corpus.

The input is JSONL, one request object per line:

```python
# Example 10-2, trimmed — uuid4(), not UUID()
def create_batch_file(entries, system_prompt, model="gpt-4o-mini",
                      filepath="batch.jsonl", max_tokens=1024) -> None:
    with open(filepath, "w") as file:
        for entry in entries:
            request = {
                "custom_id": f"request-{uuid4()}",     # how you match results back
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": entry},
                    ],
                    "max_tokens": max_tokens,
                },
            }
            file.write(json.dumps(request) + "\n")
```

```python
# Example 10-3, trimmed and with the status check untangled
async def submit_batch_job(filepath: str) -> Batch:
    file_response = await client.files.create(file=open(filepath, "rb"), purpose="batch")
    return await client.batches.create(
        input_file_id=file_response.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
        metadata={"description": "document classification job"},
    )

async def retrieve_batch_results(batch_id: str):
    batch = await client.batches.retrieve(batch_id)
    if batch.status == "completed" and batch.output_file_id is not None:
        return await client.files.content(batch.output_file_id)
    logger.warning(f"Batch {batch_id} is in {batch.status} status")
```

`custom_id` is load-bearing: results come back in arbitrary order, so it is the only way to
match a result to its input. Watch the walrus in a condition like
`status := batch.status == "completed" and ...` — that binds the whole boolean to `status`, so
the log line reports `False` instead of the actual state.

## Caching

Three kinds, and they cache different things at different layers.

### Keyword caching

Exact input match, key to value. `fastapi-cache` in two pieces:

```python
# Example 10-4
@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    redis = aioredis.from_url("redis://localhost", decode_responses=False)
    FastAPICache.init(RedisBackend(redis), prefix="fastapi-cache")
    yield

# Example 10-5
@router.post("/text")
@cache(expire=60)                # decorator goes last, below the route decorator
async def serve_text_to_text_controller(): ...
```

`decode_responses=False` matters: cached values are stored as bytes, and decoding them changes
the response format enough to break the cache.

The `@cache` decorator also injects `Request` and `Response` so it can set **cache-control
headers**, which tell the client's own cache what to do:

| directive | meaning |
| --------- | ------- |
| `max-age=N` | fresh for N seconds |
| `no-cache` | store it, but revalidate with the server every time |
| `no-store` | do not cache at all |
| `private` | browser-local only, never a shared proxy cache |

Exact matching makes this right for functions and endpoints with repeating inputs, and close to
useless for free-text prompts, where no two users type the same thing.

### Semantic caching

Embed the query, search for a near neighbour among cached keys, return its value. These two
queries hit the same entry:

- "How do you build generative services with FastAPI?"
- "What is the process of developing FastAPI services for GenAI?"

The chapter's figures: a **60–70% cache hit rate** is achievable, and a Q&A RAG application over
a large user base reduced API calls by **69%**.

Two places to put one in a RAG system, and they are not equally safe:

- **Before the vector store** — return cached documents instead of re-running retrieval. Safe.
- **Before the LLM** — return a cached completion instead of generating. Risky, and the
  chapter's example is the one to remember: *"Summarize this text in 100 words"* and
  *"Summarize this text in 50 words"* are semantically near-identical and would get the same
  answer. The service stops appearing to listen.

So cache retrieval, not generation, unless you have checked that your prompts do not vary in
ways embeddings ignore.

```python
# Examples 10-6 to 10-8, consolidated and corrected
class SemanticCacheService:
    def __init__(self, threshold: float = 0.35):
        self.embedder = AutoModel.from_pretrained(
            "jinaai/jina-embeddings-v2-base-en", trust_remote_code=True
        )
        self.euclidean_threshold = threshold
        self.cache = CacheClient()          # in-memory Qdrant
        self.docs = DocumentStoreClient()   # the real Qdrant

    async def ask(self, query: str) -> list[str] | str:
        vector = await asyncio.to_thread(self.embed, query)

        for hit in await self.cache.search(vector):
            if hit.score <= self.euclidean_threshold:      # Euclidean: lower is closer
                logger.debug(f"Cache hit at distance {hit.score:.3f}")
                return hit.payload["documents"]

        if results := await self.docs.search(vector):
            documents = [r.payload["documents"] for r in results]
            await self.cache.insert(vector, documents)
            return documents                               # return it, do not fall through

        return "No answer available."
```

Details that decide whether this works at all:

- **Vector size must match the embedder.** `jina-embeddings-v2-base-en` produces **768**
  dimensions, so a collection created with `size=384` rejects every insert.
- **Distance metric determines the comparison direction.** With `Distance.EUCLID` the score is a
  distance, so a hit is `score <= threshold`. With cosine it is a similarity and the comparison
  flips. Getting this backwards inverts the cache.
- **Use the same payload key on write and read.** Writing `{"documents": ...}` and reading
  `payload["content"]` produces a `KeyError` on every hit, which is the one path you never test.
- **Return after inserting.** Falling through to the "nothing found" branch after a successful
  database lookup means the first caller of every query gets nothing.
- **Embedding is a synchronous model call.** Wrap it in `asyncio.to_thread`, as in chapter 5.

`gptcache` does all of this if you would rather configure than build — it takes an embedding
function, a similarity evaluator, pre- and post-processing callbacks, and a threshold, then
transparently wraps the OpenAI client.

**Tuning the threshold** is the whole game. Too high and nothing matches; too low and unrelated
queries share answers. It is an experiment, not a setting.

**Eviction policy**, for when the cache fills:

| policy | removes | use when |
| ------ | ------- | -------- |
| FIFO | oldest | everything is equally important |
| **LRU** | least recently accessed | recent access predicts future access. **Start here** |
| LFU | least frequently accessed | rarely-used entries should go first |
| MRU | most recently accessed | rare; recent access predicts *non*-use |
| Random | anything | when it genuinely does not matter |

### Context / prompt caching

Different mechanism entirely: the provider caches the **precomputed attention states** for a
long prefix, so resending it costs almost nothing. Right when small requests repeatedly
reference a large fixed context — long system instructions, a document set, a code repository,
many few-shot examples.

Anthropic's published figures: **up to 90% cost reduction and 85% latency reduction** for long
prompts. The Prompt Cache paper reports time-to-first-token improvements of **8× on GPU and 60×
on CPU** with no change to output accuracy or model parameters.

```python
# Example 10-12, with a current model id
response = client.messages.create(
    model="claude-opus-5",
    max_tokens=1024,
    system=[
        {"type": "text", "text": "You are an AI assistant"},
        {"type": "text",
         "text": "<the entire content of a large document>",
         "cache_control": {"type": "ephemeral"}},     # everything before this is cached
    ],
    messages=[{"role": "user", "content": "Summarize the documents in ..."}],
)
```

**Currency note.** The mechanism is unchanged and `cache_control: {"type": "ephemeral"}` is still
the shape, but the book's surrounding details have moved on: the `anthropic-beta:
prompt-caching-2024-07-31` header is no longer needed, and `claude-3-7-sonnet-20250219` is a
retired model line — the current family is Claude Opus 5, Sonnet 5, Fable 5, and Haiku 4.5.
Three things worth knowing that the chapter does not say:

- **It is a prefix match.** The render order is `tools` → `system` → `messages`, and any byte
  change anywhere in the prefix invalidates everything after it. Stable content first, volatile
  content (timestamps, per-request ids, the actual question) after the last breakpoint.
- **Minimum cacheable prefix is around 1024 tokens.** Shorter prefixes silently do not cache.
- **Verify with `usage.cache_read_input_tokens`.** If it stays zero across repeated requests,
  something in the prefix is changing — a `datetime.now()` in the system prompt and unsorted JSON
  are the classic culprits.

Gemini's version works the same way with an explicit TTL, default one hour, minimum cache size
**32,768 tokens**. Its usage output is the clearest illustration of what is happening:

```
prompt_token_count:         696219
cached_content_token_count: 696190     # 99.996% of the prompt came from cache
candidates_token_count:         214
```

Note that `prompt_token_count` is **not** reduced — cached content is prefixed to the prompt, and
Gemini does not distinguish cached from regular input tokens in that count. The saving is in
price, not in the number.

Two consequences worth holding onto: a context cache makes requests **stateful**, since what you
sent in one affects the next; and it caches **input only**, so identical prompts still produce
different outputs. Vendor-neutral option named: MemServe.

## Quantization

Project high-precision weights into lower-precision values with scaling factors, run inference
in the low precision, convert outputs back up.

The arithmetic that makes it necessary:

| | |
| --- | --- |
| FP32 parameter | 4 bytes |
| 1B-parameter model, inference | **4 GB** |
| 1B-parameter model, fine-tuning | **24 GB** — gradients, optimizer state, activations, scratch add ~24 bytes per parameter |
| Loading overhead | an extra **5–8 GB** of VRAM on top of the weights |

Six times the weight size to fine-tune, so a 1B model needs a 24 GB card, which the best
consumer GPU barely reaches.

| format | effect |
| ------ | ------ |
| **FP32** | baseline |
| **FP16** | half the memory, little quality loss |
| **BFLOAT16** | FP32's exponent range in 16 bits — the best memory/quality balance |
| **INT8** | large savings, significant quality loss. **The most used format for inference** |
| **INT4** | balances memory and precision; viable for low-power devices |
| **INT1** | maximum reduction; still research |

A float has a **sign** bit, **exponent** bits (scale), and **mantissa** bits (precision).
Dropping to FP16 mostly sacrifices mantissa; BFLOAT16 keeps FP32's exponent range and sacrifices
more mantissa, which is why it survives the large dynamic ranges in model weights. INT8 has only
**256 representable values** against FP32's enormous range, which is what makes float-to-integer
projection hard.

Llama sizes across formats:

| model | original | FP16 | 8-bit | 6-bit | 4-bit | 2-bit |
| ----- | -------- | ---- | ----- | ----- | ----- | ----- |
| Llama 2 70B | 140 GB | 128.5 GB | 73.23 GB | 52.70 GB | 36.20 GB | 28.59 GB |
| Llama 3 8B | 16.07 GB | 14.97 GB | 7.96 GB | 4.34 GB | 4.34 GB | 2.96 GB |

Research finds 4-bit quantization holds performance close to the unquantized model. Quantization
saves memory and **can reduce inference speed**, which is not the trade people expect.

```python
# Example 10-14, trimmed
quantizer = GPTQQuantizer(
    bits=4, dataset="c4",                          # calibration data
    block_name_to_quantize="model.decoder.layers", # decoder blocks only
    model_seqlen=2048,
)
quantized_model = quantizer.quantize_model(model, tokenizer)
```

GPTQ quantizes a **175B model in about 4 GPU hours on an A100** to 3–4 bits with negligible
accuracy loss. Before spending those hours, search Hugging Face — someone has usually already
published the quantized weights.

## Structured outputs

Asking for JSON in a prompt and parsing it with regex works until it does not, and downstream
systems break on the exception. Libraries like Instructor improve reliability by retrying with
different templates, which costs extra API calls.

Native support is better:

```python
# Example 10-15, trimmed
class DocumentClassification(BaseModel):
    category: str = Field(..., description="The category of the classification")

response = await client.beta.chat.completions.parse(
    model="gpt-4o",
    messages=[...],
    response_format=DocumentClassification,       # the schema goes to the provider
)
message = response.choices[0].message
return message.parsed if message.parsed is not None else message.refusal
```

The `parsed`/`refusal` split is the part to copy: a model that declines still returns something,
and treating a refusal as a parse failure hides the reason.

Without native support, prefill the assistant turn with `{` so the model skips its preamble and
starts the JSON, then reattach it (Example 10-16). Note that assistant prefill is not universally
supported any more — it returns an error on current Claude models, where structured outputs are
the replacement.

## Prompt engineering

The chapter's framing: a model is a knowledgeable colleague with no context on your problem,
ready to work from clear instructions and a few examples. Vague prompt, average answer.

The baseline template is **role, context, task**:

- **Role** — how to behave. Research shows role assignment meaningfully shifts output; grading an
  essay as a primary school teacher differs from grading it at university standard. Absent a
  role, the model picks an average one.
- **Context** — the scenario and reference material. In RAG this is the retrieved chunks.
  Without it, the model falls back on the average of its training data.
- **Task** — unambiguous instructions, ideally with examples.

### The technique families

**In-context learning** — supply examples without touching weights.

| technique | when |
| --------- | ---- |
| Zero-shot | summarisation, Q&A the model already handles |
| Few-shot | classification, sentiment, extraction |
| Dynamic few-shot | examples pulled from a vector store per query — personalised, complex |

**Thought generation** — make the reasoning explicit.

| technique | prompt |
| --------- | ------ |
| Zero-shot CoT | "Let's think step by step" |
| Few-shot CoT | the same, with worked examples |
| Thread of thought | "Walk me through the problem in manageable parts, summarising as you go" — for chaotic input |

**Decomposition** — split the problem before solving it. *Least-to-most* (break down, then solve
each), *plan-and-solve* (plan, then execute), *tree of thoughts* (branch, then evaluate each
branch).

**Ensembling** — several attempts, aggregated. Trades cost for lower variance.
*Self-consistency* (many reasoning paths, majority vote), *MoRE* (several specialised models as
experts), *DENSE* (several few-shot prompts, aggregated), *prompt paraphrasing* (reword the same
request several ways).

**Self-criticism** — the model reviews itself. *Self-calibration*, *self-refine*, *reversing
CoT* (reconstruct the question from the answer and compare), *self-verification*, *chain of
verification* (generate checking questions and answer them), *cumulative reasoning*.

**Agentic** — prompts plus tools plus a loop. *MRKL* (tools and combine), *CRITIC* (answer,
self-check, then verify with tools), *PAL* (generate code, execute it), *ToRA* (interleave code
and reasoning), *ReAct* (thought → action → observation, repeat).

Function calling is the mechanism underneath most agentic patterns: a JSON schema per tool, the
model chooses and fills it, you execute. **Sanitise generated code before executing it** — the
chapter's own footnote, and it deserves more than a footnote.

## Fine-tuning

Consider it when: token costs are high because every prompt carries long instructions or many
examples; the domain needs expertise the model lacks; hallucinations need reducing; quality
demands more than prompting delivers and you have the data; or latency needs cutting.

Good uses: a fixed brand tone or regulatory report format; reliable structured output;
classification across hundreds of classes; specialised domain tasks; edge cases; skills hard to
articulate in a prompt; **running `gpt-4o-mini` where you needed `gpt-4o`**; complex tool use.

Three steps: prepare and upload JSONL training data, submit the job, evaluate before shipping.

```python
# Example 10-19
response = client.files.create(file=open("mydata.jsonl", "rb"), purpose="fine-tune")
client.fine_tuning.jobs.create(training_file=response.id, model="gpt-4o-mini-2024-07-18")
```

Pricing reference from the book: **$25 per 1M training tokens** for `gpt-4o-2024-08-06`.

The chapter's own advice is to avoid it. Prompt iteration takes minutes; a fine-tune takes a
dataset and a training run. And the prompt engineering is not wasted if you end up fine-tuning
anyway — it is how you produce good training data.

The cost nobody prices in: **a fine-tuned model does not benefit from newer base models.**

## For this repo

No `examples/` yet. Build order, by return on effort:

1. **`fastapi-cache` on the deterministic endpoints** with a Redis backend — the same Redis
   chapter 9 wants for rate-limit counters.
2. **Prompt caching** if the service uses a provider that supports it. Long system prompt and
   RAG context first in the request, the user's question last, then check
   `cache_read_input_tokens` is non-zero.
3. **Structured outputs** on anything feeding a downstream system, reusing chapter 4's Pydantic
   schemas as the response format.
4. **A semantic cache in front of the Qdrant retrieval step** from chapter 5 — not in front of
   the LLM. 768-dimensional collection, LRU eviction, threshold tuned by experiment.
5. **A prequantized model** from Hugging Face rather than a quantization run. INT8 or 4-bit
   GPTQ, already published.
6. **Fine-tuning: no.** Nothing here justifies it, and prompt engineering has not been exhausted.

Every system prompt in this repo should follow role–context–task; it is free and it is the
largest single quality lever available.

---

*Study notes from* **Building Generative AI Services with FastAPI** *by Alireza Parandeh
(O'Reilly, 2025) — summarised for personal reference, with short cited excerpts. All ideas and
examples are the author's; see [Attribution](../README.md#attribution). Buy the book:
<https://buildinggenai.com>*
