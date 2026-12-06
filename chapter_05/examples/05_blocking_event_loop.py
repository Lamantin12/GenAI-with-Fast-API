import os

from dotenv import load_dotenv
from fastapi import FastAPI
from openai import AsyncOpenAI, OpenAI

load_dotenv()
API_KEY = os.environ["OPENAI_API__KEY"]
MODEL = os.environ["OPENAI_API__MODEL"]
BASE_URL = os.environ["OPENAI_API__BASE"]

app = FastAPI()
sync_client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
async_client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)


# Sync client inside async def: blocks the event loop, every other request waits
@app.get("/block")
async def block_server_controller(prompt: str = "Inspire me"):
    completion = sync_client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": prompt}]
    )
    return completion.choices[0].message.content


# Plain def: FastAPI runs it in a threadpool, so it doesn't block, but it holds a thread
@app.get("/slow")
def slow_text_generator(prompt: str = "Inspire me"):
    completion = sync_client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": prompt}]
    )
    return completion.choices[0].message.content


# Async client inside async def: awaits the network call and frees the loop
@app.get("/fast")
async def fast_text_generator(prompt: str = "Inspire me"):
    completion = await async_client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": prompt}]
    )
    return completion.choices[0].message.content
