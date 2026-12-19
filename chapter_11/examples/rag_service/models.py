import os

import aiohttp
from dotenv import load_dotenv
from loguru import logger

load_dotenv()
# vLLM runs on 8001 because FastAPI already uses 8000 (see vllm_server.sh)
VLLM_URL = "http://localhost:8001/v1/chat/completions"
VLLM_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


async def generate_text(prompt: str, temperature: float = 0.7) -> str:
    system_prompt = "You are an AI assistant"
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    data = {"model": VLLM_MODEL, "temperature": temperature, "messages": messages}
    headers = {"Authorization": f"Bearer {os.environ.get('VLLM_API_KEY')}"}
    try:
        async with aiohttp.ClientSession() as session:
            response = await session.post(VLLM_URL, json=data, headers=headers)
            predictions = await response.json()
    except Exception as e:
        logger.error(f"Failed to obtain predictions from VLLM - Error: {e}")
        return "Failed to obtain predictions from VLLM - See server logs for more details"
    try:
        output = predictions["choices"][0]["message"]["content"]
        logger.debug(f"Generated text: {output}")
        return output
    except KeyError as e:
        logger.error(f"Failed to parse predictions from VLLM - Error: {e} - Response: {predictions}")
        return "Failed to parse predictions from VLLM - See server logs for more details"
