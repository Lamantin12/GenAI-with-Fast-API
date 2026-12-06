import os

from dotenv import load_dotenv
from fastapi import Body, FastAPI
from openai import AsyncOpenAI, OpenAI

load_dotenv()
API_KEY = os.environ["OPENAI_API__KEY"]
MODEL = os.environ["OPENAI_API__MODEL"]
BASE_URL = os.environ["OPENAI_API__BASE"]

app = FastAPI()
sync_client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
async_client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)


@app.post("/sync")
def sync_generate_text(prompt: str = Body(...)):
    completion = sync_client.chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        model=MODEL,
    )
    return completion.choices[0].message.content


@app.post("/async")
async def async_generate_text(prompt: str = Body(...)):
    completion = await async_client.chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        model=MODEL,
    )
    return completion.choices[0].message.content
