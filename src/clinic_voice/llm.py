"""Streaming chat replies from Groq (OpenAI-compatible API), over httpx.

The protocol: POST the conversation with "stream": true. Groq answers with
Server-Sent Events, one line per piece:

    data: {"choices":[{"delta":{"role":"assistant"}}]}       <- no text yet
    data: {"choices":[{"delta":{"content":"Sure, "}}]}       <- answer text
    data: {"choices":[{"delta":{"content":"what time?"}}]}
    data: {"choices":[{"delta":{}}], "x_groq":{"usage":{...}}} <- token counts
    data: [DONE]

We yield only answer text. Reasoning ("thinking") pieces, if a model sends
any, are skipped: they are never spoken.
"""

import asyncio
import json
import time
from collections.abc import AsyncIterator, Iterable

import httpx
from pydantic import SecretStr

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

GROQ_TIME_KEYS = ("queue", "prompt", "completion", "total", "wait", "net")


def groq_times(usage: dict | None, wait_s: float | None) -> dict[str, int | None]:
    """D-033: where one reply's time went, in ms. Groq's own figures (queue,
    prompt, completion, total; Groq's total leaves out the queue) and our
    wait from request sent to first text. net = wait - queue - total: the
    network and anything else outside Groq. None where a figure is missing.
    For a JSON reply the first text is the whole reply (it comes in one piece)."""
    u = usage or {}

    def ms(key: str) -> int | None:
        v = u.get(key)
        return round(v * 1000) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    t = {k: ms(f"{k}_time") for k in ("queue", "prompt", "completion", "total")}
    t["wait"] = round(wait_s * 1000) if wait_s is not None else None
    parts = (t["wait"], t["queue"], t["total"])
    t["net"] = t["wait"] - t["queue"] - t["total"] if None not in parts else None
    return t


def groq_summary(rows: Iterable[dict]) -> dict[str, int]:
    """D-033: p50 and max of each figure over a call's replies; missing ones skipped."""
    rows = list(rows)
    out = {"n": len(rows)}
    for k in GROQ_TIME_KEYS:
        v = sorted(r[k] for r in rows if r.get(k) is not None)
        if v:
            out[f"{k}_p50"] = v[(len(v) - 1) // 2]
            out[f"{k}_max"] = v[-1]
    return out


class LlmError(Exception):
    """The reply failed: refused, rate limited, timed out or broke mid-stream.
    code: Groq's error code when it gave one (e.g. "json_validate_failed")."""

    def __init__(self, message: str, code: str | None = None,
                 retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.retry_after_s = retry_after_s  # Groq's wait, for rate limits (D-022)


class GroqChat:
    def __init__(
        self,
        client: httpx.AsyncClient,
        api_key: SecretStr,
        model: str,
        *,
        url: str = GROQ_URL,
        max_tokens: int = 120,
        temperature: float = 0.3,
        reasoning_effort: str | None = "none",
        timeout_s: float = 3.0,
        first_text_s: float = 0,
        response_format: dict | None = None,
    ) -> None:
        # The client is shared by every call in the process so requests
        # reuse one TLS connection instead of a new handshake each turn.
        self._client = client
        self._api_key = api_key
        self._url = url
        self.model = model
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._reasoning_effort = reasoning_effort
        self._response_format = response_format  # enforced JSON reply (D-021)
        # read timeout = longest silence allowed between bytes, so it covers
        # both "no first token" and "stalled mid-reply".
        self._timeout = httpx.Timeout(timeout_s)
        self.last_usage: dict | None = None
        self.remaining_tokens: str | None = None  # tokens/min left (rate limit)
        self.last_wait_s: float | None = None  # request sent -> first text (D-033)
        # D-035: no text this long after sending -> ask once more (0: never).
        self._first_text_s = first_text_s
        self.slow_retries = 0            # this call's retries so far
        self.last_slow_retry = False     # did the latest request need one?

    async def stream(self, messages: list[dict], plain: bool = False) -> AsyncIterator[str]:
        """plain=True: no reply format, so Groq has nothing to reject (D-021 fallback)."""
        body = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "max_completion_tokens": self._max_tokens,
            "temperature": self._temperature,
        }
        if self._reasoning_effort:
            body["reasoning_effort"] = self._reasoning_effort
        if self._response_format and not plain:
            body["response_format"] = self._response_format
        self.last_slow_retry = False
        if self._first_text_s > 0:
            replies = self._stream_once(body)
            try:
                try:
                    async with asyncio.timeout(self._first_text_s):
                        first = await anext(replies)
                except StopAsyncIteration:
                    return  # an empty reply: the session asks again itself (D-017)
                except TimeoutError:
                    # Stuck in Groq's queue (D-033): nothing reached the caller
                    # yet, so the same request once more costs them nothing.
                    self.slow_retries += 1
                    self.last_slow_retry = True
                else:
                    yield first
                    async for piece in replies:
                        yield piece
                    return
            finally:
                await replies.aclose()
        async for piece in self._stream_once(body):  # the retry: no deadline of its own
            yield piece

    async def _stream_once(self, body: dict) -> AsyncIterator[str]:
        headers = {"Authorization": f"Bearer {self._api_key.get_secret_value()}"}
        self.last_usage = None
        self.last_wait_s = None
        sent = time.monotonic()

        try:
            async with self._client.stream(
                "POST", self._url, json=body, headers=headers, timeout=self._timeout
            ) as response:
                self.remaining_tokens = response.headers.get("x-ratelimit-remaining-tokens")
                if response.status_code != 200:
                    retry = response.headers.get("retry-after")
                    limited = response.status_code == 429
                    try:
                        wait = float(retry) if retry else None
                    except ValueError:
                        wait = None
                    raise LlmError(
                        f"groq HTTP {response.status_code}" + (f", retry after {retry}s" if retry else ""),
                        code="rate_limited" if limited else None,
                        retry_after_s=wait if limited else None,
                    )
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue  # blank keep-alive lines between events
                    payload = line[len("data: "):]
                    if payload == "[DONE]":
                        return
                    chunk = json.loads(payload)
                    if "error" in chunk:
                        # Type and code only: failed_generation holds the model's words.
                        err = chunk["error"]
                        code = err.get("code")
                        raise LlmError(f"groq error mid-stream: {err.get('type', '?')} {code or ''}".strip(),
                                       code=code)
                    usage = chunk.get("x_groq", {}).get("usage") or chunk.get("usage")
                    if usage:
                        self.last_usage = usage
                    for choice in chunk.get("choices", []):
                        text = choice.get("delta", {}).get("content")
                        if text:
                            if self.last_wait_s is None:
                                self.last_wait_s = time.monotonic() - sent
                            yield text
        except httpx.TimeoutException as e:
            raise LlmError(f"groq timeout ({type(e).__name__})") from None
        except httpx.HTTPError as e:
            raise LlmError(f"groq unreachable ({type(e).__name__})") from None
        except json.JSONDecodeError:
            raise LlmError("groq sent malformed data") from None
