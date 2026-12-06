# Start the server first:  uv run fastapi dev chapter_05/examples/04_sync_vs_async_openai.py
# Then run:                uv run python chapter_05/examples/04_use_example.py
import asyncio
import time

import httpx

BASE_URL = "http://127.0.0.1:8000"
PROMPT = "How are you?"
USERS = 5


async def ask(client: httpx.AsyncClient, endpoint: str, user: int, start: float) -> None:
    # ?user=N is ignored by the app but shows up in the server log, so you can match requests
    response = await client.post(endpoint, params={"user": user}, json=PROMPT)
    response.raise_for_status()
    answer = response.json().replace("\n", " ")[:60]
    print(f"  user {user} got answer after {time.perf_counter() - start:5.2f}s: {answer!r}")


async def run(endpoint: str) -> None:
    print(f"\n{USERS} users -> {endpoint}")
    start = time.perf_counter()
    # LLM calls can take longer than httpx's 5s default timeout
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=120) as client:
        await asyncio.gather(*(ask(client, endpoint, u, start) for u in range(1, USERS + 1)))
    print(f"  total: {time.perf_counter() - start:.2f}s")


async def main() -> None:
    for endpoint in ("/sync", "/async"):
        await run(endpoint)


asyncio.run(main())
