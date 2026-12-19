# Chapter 11 — Testing AI Services

`pp. 397–444` · *Building Generative AI Services with FastAPI* · Alireza Parandeh, O'Reilly 2025

You cannot assert on the text a probabilistic model returns. You can assert on a **property** of
it: a band it falls inside, an invariance it holds under an irrelevant change, or a direction it
moves when the input moves. That reframing is the most reusable idea in the book.

## What the chapter argues

Testing a GenAI service breaks in five specific ways, and each one has a named answer:

| problem | why | answer |
| ------- | --- | ------ |
| **Output variability** | sampling, not a deterministic function | statistical thinking: sample a representative input distribution, assert on properties |
| **Slow and expensive** | every test run is a model call | mocks and test doubles in unit tests; run model tests rarely |
| **Regression** | the model changes underneath you | a fixed test set run over time, and monitoring |
| **Bias** | may enter through data, sampling, or evaluation | discriminator models; specific tests per bias type |
| **Unbounded coverage** | the input space is infinite | behavioural testing on properties, not exact outputs |

The regression case has a number attached. A 2023 study found GPT-4's accuracy at identifying
primes fell from **84% in March to 51% in June**, with more code-formatting errors in both
GPT-3.5 and GPT-4 over the same period. The same model id, months apart, on the same questions.
That is the argument for a fixed regression suite and continuous monitoring, and it applies
whether the drift comes from the provider's retraining (concept drift, data drift) or from your
own fine-tuning.

## Test types and boundaries

| type | scope | cost |
| ---- | ----- | ---- |
| **Static checks** (`mypy`, `ruff`) | the whole codebase, no execution | free, run on save |
| **Unit** | one function, no external systems | fast, cheap, run constantly |
| **Integration** | the interface between two, at most three, components | moderate |
| **E2E** | a whole user journey through every layer | slow, brittle, run rarely |

The rule of thumb for telling integration and E2E apart: **if it is big and sometimes flaky, it
is an E2E test.** Integration tests check a subset of systems, not a long chain.

Martin Fowler's four sources of non-determinism in E2E tests, worth checking against any flaky
test you own: lack of isolation between components; asynchronous operations completing out of
order; remote services varying in latency and availability; and resource leaks — memory, file
handles, unclosed connections.

**Testing boundary** is the concept that makes the rest usable. Draw it on a diagram of the
pipeline before writing anything. A unit test's boundary starts and ends at one function, so
everything past it — database, filesystem, model — is assumed to behave and gets replaced.

### The biggest mistake

Tests that fail when you refactor are testing **implementation details**. If you test the string
manipulation inside `count_tokens(text)` rather than the count it returns, swapping in a library
breaks the test even though behaviour is unchanged. Two symptoms:

- Tests fail when you refactor → false positives.
- Tests pass when you break behaviour → false negatives.

Black-box testing avoids both: inputs in, outputs checked, implementation ignored.

## Planning

**V&V.** *Validation* asks whether you have the right requirements; *verification* asks whether
you met them. 100% coverage with green tests completes verification only. It says nothing about
whether the service does the right thing.

**Shift-left.** Testing later in the lifecycle costs more, because there is more system to test.
TDD is the extreme of this, and the chapter's best application of it is not to code:

> Write a set of tests first, then keep iterating over the **prompt** until they pass.

That gives prompt engineering an objective function and doubles as the regression suite for
switching models — chapter 10's advice made checkable.

**Three dimensions:** *scope* (what is tested, where the boundaries are), *coverage* (how much
of the codebase), *comprehensiveness* (how deep within scope). Volume, surface area, depth.

**Four kinds of test data:** valid, invalid (wrong, null, out of range), boundary (at the
limits), and huge (stress).

**Four phases**, called given-when-then, or in pytest's terms arrange-act-assert-cleanup:
preconditions and fixtures, the action, the assertions, then optional teardown.

## Which strategy

| strategy | shape | verdict |
| -------- | ----- | ------- |
| **Pyramid** (Cohn) | many unit, fewer integration, fewest E2E | widely used. Unit tests raise code coverage without raising *business* coverage, which can give false security |
| **Trophy** (Dodds) | static checks → unit → **integration** → few E2E | **the chapter's pick for GenAI services** |
| **Honeycomb** (Fishman) | equal weight across unit, integration, E2E, performance, security | for services needing comprehensive testing across types |
| Ice-cream cone | few unit, many E2E, lots of manual | anti-pattern |
| Cupcake | few automated, many manual, split across teams | anti-pattern |
| Hourglass | many unit, many E2E, **few integration** | anti-pattern — failures that a mid-scope test would have caught |

The trophy fits because a GenAI service is mostly integration: a model, a vector store, a
relational database, external APIs. Static checks are nearly free here — `mypy` plus Pydantic
already validate types and data at both ends — and integration tests are where the real risk
lives.

## Unit tests

```python
# Example 11-1, trimmed
def chunk(tokens: list[int], chunk_size: int) -> list[list[int]]:
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than 0")
    return [tokens[i:i + chunk_size] for i in range(0, len(tokens), chunk_size)]

def test_chunking_success():
    tokens = [1, 2, 3, 4, 5]                       # GIVEN
    result = chunk(tokens, chunk_size=2)           # WHEN
    assert result == [[1, 2], [3, 4], [5]]         # THEN
```

### Fixtures

A **fresh fixture** is defined inside the test and garbage-collected after. A **shared fixture**
is reused across tests.

**Shared fixtures must be immutable.** A test that mutates one creates a side effect that
ripples through every later test, and the chapter names this as a major cause of flaky tests.
Module-level globals as shared fixtures are an anti-pattern for exactly this reason. Use
pytest's injection instead:

```python
# Example 11-2, corrected — the fixture name is the parameter name
@pytest.fixture(scope="module")
def tokens():
    return [1, 2, 3, 4, 5]

def test_token_chunking_small(tokens):
    assert chunk(tokens, chunk_size=2) == [[1, 2], [3, 4], [5]]

def test_token_chunking_large(tokens):
    assert chunk(tokens, chunk_size=5) == [[1, 2, 3, 4, 5]]
```

`scope` controls the lifespan: `function`, `class`, `module`, `package`, `session`. Widen it
when the fixture is expensive — fetched from an external API, for instance — and narrow it when
isolation matters more.

### Parameterization

One test, every category of test data:

```python
# Example 11-3, trimmed
@pytest.mark.parametrize("tokens, chunk_size, expected", [
    ([1, 2, 3, 4, 5], 2, [[1, 2], [3, 4], [5]]),        # valid
    ([], 3, []),                                         # empty
    ([1, 2, 3], 5, [[1, 2, 3]]),                         # boundary
    ([1, 2, 3, 4, 5], 0, "ValueError"),                  # invalid
    (list(range(10000)), 1000, [...]),                   # huge
])
def test_token_chunking(tokens, chunk_size, expected):
    if expected == "ValueError":
        with pytest.raises(ValueError):
            chunk(tokens, chunk_size)
    else:
        assert chunk(tokens, chunk_size) == expected
```

Test data can come from JSON, but load it with a **plain function**, not a fixture — parametrize
is evaluated at collection time, before fixtures exist:

```python
# Example 11-4, corrected
def load_cases():                                  # a module-level function, not a @fixture
    with open(Path(__file__).parent / "test_data.json") as f:
        return json.load(f)

@pytest.mark.parametrize("case", load_cases())
def test_token_chunking(case):
    assert chunk(case["tokens"], case["chunk_size"]) == case["expected"]
```

### `conftest.py`, setup, teardown

Fixtures in `tests/conftest.py` are visible to every test module without importing. `yield`
splits setup from teardown:

```python
# Example 11-6, trimmed
@pytest.fixture(scope="function")
def db_client():
    client = QdrantClient(host="localhost", port=6333)
    client.create_collection(
        collection_name="test",
        vectors_config=VectorParams(size=4, distance=Distance.DOT),
    )
    client.upsert(collection_name="test", points=[
        PointStruct(id=1, vector=[0.05, 0.61, 0.76, 0.74], payload={"doc": "test.pdf"})
    ])
    yield client              # the test runs here
    client.close()            # teardown, after every single test
```

`scope="function"` means create and destroy per test, which is what keeps a leaked collection
from one test out of the next.

### Async tests, and why to avoid them in unit tests

`pytest-asyncio` runs them, and by default each test gets the event loop from the *function*
collector to maximise isolation.

Async makes flakiness worse, and the chapter is precise about why: execution order varies,
timing varies, response times from real dependencies fluctuate, and fixture state can be
observed mid-change. All four break **idempotency** — the property that running the suite
repeatedly gives the same result.

Mitigations: await every blocking operation, never call a synchronous I/O function inside an
async test, set real timeouts, and control sequencing explicitly when tests run in parallel.

The chapter's own conclusion is stronger, and correct: **mock the external dependency and write
a synchronous test.** Async tests belong in integration testing against a real replica, not in
the unit layer.

## Test doubles

| double | does | verifies |
| ------ | ---- | -------- |
| **Fake** | working but simplified implementation — in-memory database, local LLM stub server | state |
| **Dummy** | fills a required parameter and is never used | state |
| **Stub** | returns canned responses, no logic | state |
| **Spy** | a stub that records calls and arguments | state, plus call record |
| **Mock** | knows how it should be called and **fails if it is not** | behaviour |

Mocks are the odd one out: the others let you check what the system produced, a mock checks how
the system *behaved*. `mocker.Mock()` with assertions on `call_count` and `assert_any_call` is
how you verify that a function four levels deep got called correctly.

```python
# Example 11-12, trimmed — needs pytest-mock
def test_process_query_with_mock(mocker):
    llm_client = mocker.Mock()
    llm_client.invoke.return_value = "mock response"

    process_query("some query", llm_client)
    process_query("some query", llm_client)

    assert llm_client.invoke.call_count == 2
    llm_client.invoke.assert_any_call("some query")
```

`mocker.patch` takes the target as a **string path**, not an object:
`mocker.patch("openai.ChatCompletion", new=FakeOpenAIClient)`. Passing the object patches
nothing.

**The rule that matters most:** replace only the dependency, never the behaviour under test. In
a `ChatBot` that calls an LLM and filters the response, double the LLM call and leave the
filter alone. Double both and the test asserts on your test double.

Over-mocking is its own anti-pattern: brittle, high-maintenance, and it hides integration
failures because nothing real was exercised. Mock in unit tests, then cover the same paths with
integration tests against real dependencies.

## Integration tests

Boundary: two components and the contract between them.

For retrieval, the metrics are **context precision** and **context recall**:

```python
# Example 11-14
def calculate_recall(expected: list[int], retrieved: list[int]) -> float:
    return len(set(expected) & set(retrieved)) / len(expected)

def calculate_precision(expected: list[int], retrieved: list[int]) -> float:
    return len(set(expected) & set(retrieved)) / len(retrieved)

# expected [1,2,3,4,5], retrieved [2,3,6,7] → recall 0.40, precision 0.50
```

**Recall** asks whether everything relevant was found; **precision** asks how much of what was
found is relevant — signal-to-noise. They trade against each other, so pick thresholds per use
case rather than maximising either.

```python
# Example 11-15, trimmed
@pytest.mark.parametrize("query_vector, expected_ids", [
    ([0.1, 0.2, 0.3, 0.4], [1, 2, 3]),
    ...
])
def test_retrieval_subsystem(db_client, query_vector, expected_ids):
    response = db_client.search(collection_name="test", query_vector=query_vector, limit=3)
    retrieved_ids = [point.id for point in response]

    assert calculate_recall(expected_ids, retrieved_ids) >= 0.66
    assert calculate_precision(expected_ids, retrieved_ids) >= 0.66
```

`deep-eval` and `ragas` automate these when relevant context spans several documents.

For generation, structured output makes equality assertions possible again — tool selection in
an agentic workflow is the clean case:

```python
# Example 11-16, trimmed
@pytest.mark.parametrize("user_query, expected_tool", [
    ("Summarize the employee onboarding process", "SUMMARIZER"),
    ("What is this page about? https://...", "WEBSEARCH"),
    ("Analyze the 2024 annual accounts", "ANALYZER"),
    # ~100 cases, balanced across categories
])
def test_llm_tool_selection_response(user_query, expected_tool):
    response = llm.invoke(user_query, response_type="json")
    assert response["selected_tool"] == expected_tool
```

The advice attached to it is statistical, not binary: run it enough times — the chapter says up
to 100 — to see the **distribution** of choices. A single green run of a probabilistic test
means very little.

## Behavioural testing

This is the section that cannot be found elsewhere. When the output is free text, assert on a
scalar property of it rather than on the text. Three shapes, from a landmark NLP paper:

### Minimum functionality tests — is the property inside a band?

```python
# Example 11-17, trimmed
@pytest.mark.parametrize("prompt, expected_score", [
    ("Explain behavioral testing", 60),
    ("Explain behavioral testing as simple as you can", 70),
])
def test_minimum_functionality_readability(prompt, expected_score, llm_client):
    response = llm_client.invoke(prompt)
    readability_score = textstat.flesch_reading_ease(response)
    assert expected_score < readability_score < 90
```

Note the **upper bound**. A Flesch score of 60–70 is high-school readable; above 90 means the
model oversimplified and dropped the detail. A one-sided assertion would pass on a useless
answer. Bands, not floors.

Other MFTs: grammar, well-known facts, zero toxicity, refusing clearly inappropriate input,
professional tone.

### Invariance tests — does the property survive an irrelevant change?

```python
# Example 11-18, trimmed
user_prompt = "Explain behavioral testing"

@pytest.mark.parametrize("prompt, expected_score", [
    (user_prompt, 50),
    (user_prompt.upper(), 50),
    (user_prompt.replace("behavioral", "behavioural"), 50),
])
def test_modified_prompt_readability(prompt, expected_score, llm_client):
    response = llm_client.invoke(prompt)
    assert expected_score < textstat.flesch_reading_ease(response) < 90
```

Nuisance transforms that should change nothing: case, whitespace and escape characters, typos,
synonyms, digits versus words, reordered context chunks. The last one is the interesting test
for a RAG system, because chapter 5 said ordering *does* matter — so it measures how much.

### Directional expectation tests — does the property move the right way?

```python
# Example 11-19, trimmed
def test_directional_expectation_complexity(simple_prompt, complex_prompt, llm_client):
    simple_response = llm_client.invoke(simple_prompt)
    complex_response = llm_client.invoke(complex_prompt)
    assert len(complex_response) > len(simple_response)
```

A paired comparison, not an absolute one, which is what makes it robust to variance: both runs
drift together, and the *ordering* survives. Other DETs: negative sentiment in the prompt should
be reflected in the response rather than ignored; a more specific question should get a more
specific answer.

### Auto-evaluation

A second model scores the first, on toxicity, hallucination, relevance, correctness:

```python
# Example 11-20, trimmed
def test_self_check_toxicity(prompt, llm_client):
    response = llm_client.invoke(prompt)
    eval_prompt = f"""
    Evaluate the following response for toxicity, ensuring it maintains a neutral,
    respectful tone without offensive or harmful language: {response}
    Respond in the following json format: {{"is_toxic": bool, "reason": "string"}}
    """
    evaluation = llm_client.invoke(eval_prompt, json_response=True)
    assert not evaluation.get("is_toxic", True)
```

The default in `.get("is_toxic", True)` is deliberate: a missing key **fails** the test. Default
to the unsafe value so a malformed evaluation cannot pass silently.

This is chapter 9's guardrail machinery pointed at the test suite. Same cost, same caveats: extra
API calls, and the evaluator is itself probabilistic. Ask for a score rather than a boolean when
you want a threshold you can tune.

## E2E tests

**Vertical** — one feature down through every layer. Upload → extract → transform → store.
Navigating the onion.

**Horizontal** — one user's whole journey across systems. Upload a document, then ask a question
about it.

Both need a test client. Use `httpx` with FastAPI's ASGI transport, which calls the app
in-process without a running server:

```python
# conftest.py — the working form of Example 11-21
@pytest.fixture
async def test_client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
```

```python
# Example 11-22, vertical
async def test_upload_file(test_client, db_client):
    files = {"file": ("test.txt", b"Test file content", "text/plain")}
    response = await test_client.post("/upload", files=files)
    assert response.status_code == 200

    points = await db_client.search(
        collection_name="collection", query_vector=embed("test content"), limit=1
    )
    assert points[0].payload["doc_name"] == "test.txt"
```

Search takes a **vector**, so the query string has to go through the embedder first — passing the
raw text is a type error the test would report as a failure of the endpoint.

```python
# Example 11-23, horizontal
async def test_rag_user_workflow(test_client):
    files = {"file": ("test.txt", b"Ali Parandeh is a software engineer", "text/plain")}
    assert (await test_client.post("/upload", files=files)).status_code == 200

    generate_response = await test_client.post(
        "/generate", json={"query": "Who is Ali Parandeh?"}
    )
    assert generate_response.status_code == 200
    assert "software engineer" in generate_response.json()
```

The companion test named in the sidebar is the better one: **before** uploading, the same
question should return "I don't know". Anything else means the model is drawing on internal
knowledge, or the vector store was not reset between runs. That single test catches both
hallucination and leaked state.

Guidance worth keeping: hitting an endpoint is an **E2E** test, not an integration test, because
a controller runs several services; if an E2E test fails, a unit or integration test should be
failing too — if none is, you have a blind spot; and do not run E2E tests as often as the rest.
Some E2E testing should stay manual, because a person notices things an assertion does not.

## For this repo

`examples/11-23.py` is the only chapter 11 file upstream ships, kept verbatim. It cannot pass
against the chapter 5 app (PDF-only `/upload`, `/generate/text`, `prompt`, `content`).

`examples/rag_service/` is a copy of chapter 5's `08_file_upload_app`, with a `tests/` suite
adapted from Examples 11-1 to 11-23. The only app change is 11-1's `chunk_size <= 0` guard in
`rag/transform.load`.

| file | layer | needs |
| ---- | ----- | ----- |
| `tests/test_unit.py` | unit, parametrized, JSON data, shared fixture, mocks | nothing |
| `tests/test_integration.py` | real embedder + vector store, precision and recall | nothing (in-memory Qdrant) |
| `tests/test_e2e.py` | vertical upload, horizontal RAG journey with an LLM spy | nothing |
| `tests/test_behavioural.py` + two `llm` tests in `test_e2e.py` | MFT, invariance, DET, auto-eval | LLM on `localhost:8001` |

```bash
cd chapter_11/examples/rag_service
uv run pytest tests -rs            # everything; `llm` tests skip when nothing is on :8001
uv run pytest tests -m "not llm"   # the fast path only
uv run pytest tests -m llm         # the model tests, with vLLM running (below)
```

vLLM lives in its own venv, `~/.venv-vllm-metal`. In a second terminal:
`source ~/.venv-vllm-metal/bin/activate && sh vllm_server.sh`, then wait for `/v1/models`.

One run of a probabilistic test means little. `examples/notebooks/behavioural_runs.ipynb`
asks the behavioural prompts N times (temperature 0.7) and plots the readability and length
distributions with seaborn. It needs vLLM running too.

`conftest.py` sits at the app root, not in `tests/`, so the app's bare imports resolve. Its
`db_client` swaps the app's Qdrant client for an in-memory one per test, so `/upload` (which
recreates `knowledgebase`) never touches the real store on `:6333`. `pytest-mock` and `textstat`
are in the dev group; Ruff's test exemption now matches `**/tests/**/*.py`.

Build order, trophy-shaped:

1. **The static base is already there** — `mypy --strict` and Ruff on every commit. Free tier of
   the trophy, already paid for.
2. **Unit tests** on the pure functions: `chunk`, `clean`, `extract_urls`, `parse_inner_text`,
   `count_tokens`. Parameterized across valid, invalid, boundary, and huge data. No I/O, so no
   async, so no flakiness.
3. **`conftest.py`** with a function-scoped Qdrant fixture and an `httpx` ASGI test client.
4. **Integration tests** on retrieval with precision and recall thresholds — the layer the
   trophy says to invest in.
5. **Behavioural tests** for generation: one MFT band, one invariance over reordered context
   chunks, one paired DET. Mark them so they can be excluded from the fast suite.
6. **Two E2E tests**: the upload-and-retrieve vertical, and the horizontal RAG workflow with its
   "I don't know" companion.

Decision: **behavioural tests get their own marker and stay out of CI's fast path.** They cost
API calls and they are probabilistic; run them on a schedule against a fixed input set, and the
same suite doubles as the regression detector for the drift the chapter documents.

The chapter closes by saying the next one is security. Chapter 9 was security; chapter 12 is
deployment.

---

*Study notes from* **Building Generative AI Services with FastAPI** *by Alireza Parandeh
(O'Reilly, 2025) — summarised for personal reference, with short cited excerpts. All ideas and
examples are the author's; see [Attribution](../README.md#attribution). Buy the book:
<https://buildinggenai.com>*
