import asyncio
import email.utils
import os
import time

import httpx

from .protocol import request_body

DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"

MOCK_ANSWERS = (
    "I would buy this for my usual lunches.",
    "I would probably pass because what I have already works.",
    "I need more information before I can decide.",
    "If there is a socket at lunch I might consider buying it.",
    "I am interested but I would compare the price first.",
)


class Provider:
    def __init__(self, exe, transport=None):
        self.exe = exe
        self.client = None
        if exe.provider == "deepseek":
            key = os.environ.get("DEEPSEEK_API_KEY")
            if not key:
                raise ValueError("DEEPSEEK_API_KEY is missing")
            self.client = httpx.AsyncClient(
                headers={"Authorization": "Bearer " + key},
                timeout=exe.timeout_seconds,
                transport=transport,
                follow_redirects=False,
            )

    async def close(self):
        if self.client:
            await self.client.aclose()

    async def request(self, messages, sample_id):
        if self.client is None:
            await asyncio.sleep(0.005)
            body = dict(
                id=f"mock-{sample_id}",
                model=self.exe.model,
                choices=[
                    dict(
                        finish_reason="stop",
                        message=dict(content=MOCK_ANSWERS[(sample_id - 1) % len(MOCK_ANSWERS)]),
                    )
                ],
                usage=dict(prompt_tokens=40, completion_tokens=16),
            )
            return 200, body, 0
        response = await self.client.post(DEEPSEEK_URL, json=request_body(self.exe, messages))
        delay = 0
        header = response.headers.get("Retry-After")
        if header:
            try:
                delay = max(0, int(header))
            except ValueError:
                try:
                    delay = max(
                        0, email.utils.parsedate_to_datetime(header).timestamp() - time.time()
                    )
                except (ValueError, TypeError, OverflowError):
                    pass
        if response.status_code != 200:
            # Error bodies can echo credentials or material.
            return response.status_code, {}, delay
        try:
            body = response.json()
        except (ValueError, UnicodeError):
            body = {"unparsed_text": response.text}
        return 200, body, delay
