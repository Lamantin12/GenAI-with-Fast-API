import os

import aiofiles
from aiofiles.os import makedirs
from fastapi import UploadFile

DEFAULT_CHUNK_SIZE = 1024 * 1024 * 50  # 50 megabytes


async def save_file(file: UploadFile) -> str:
    await makedirs("uploads", exist_ok=True)
    # basename drops any path in the client-sent name, so "../../x.pdf" can't escape uploads/
    filepath = os.path.join("uploads", os.path.basename(file.filename))
    async with aiofiles.open(filepath, "wb") as f:
        while chunk := await file.read(DEFAULT_CHUNK_SIZE):
            await f.write(chunk)
    return filepath
