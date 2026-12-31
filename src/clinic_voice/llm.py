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
import contextlib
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
        hedge_s: float = 0,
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
        # D-053: no text this long after sending -> send the same request
        # again, keep both, use whichever answers first (0: never).
        self._hedge_s = hedge_s
        self.hedges = 0                  # this call's second requests so far
        self.hedge_wins = {"first": 0, "second": 0}   # which one answered
        self.last_hedge: str | None = None   # latest request: None, "first", "second" or "none"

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
        self.last_hedge = None
        self.last_usage = self.last_wait_s = None
        if self._hedge_s <= 0:
            rec: dict = {}
            try:
                async for piece in self._stream_once(body, rec):
                    yield piece
            finally:
                self._keep(rec)
            return
        async for piece in self._hedged(body):
            yield piece

    def _keep(self, rec: dict) -> None:
        """The answering request's figures (D-033) become the call's."""
        self.last_usage = rec.get("usage")
        self.last_wait_s = rec.get("wait")
        if "remaining" in rec:
            self.remaining_tokens = rec["remaining"]

    async def _hedged(self, body: dict) -> AsyncIterator[str]:
        """D-053: if no text comes by the hedge time, send the same request
        again but keep the first: whichever sends text first is used and
        the other cancelled. Nothing has reached the caller yet, so the
        second request costs them nothing. An error or empty reply before
        the hedge time is final (errors and empty replies have their own
        handling); after it, the other request still counts."""
        tries = []   # (name, stream, record, task waiting for its first piece)

        def start(name: str) -> None:
            rec: dict = {}
            replies = self._stream_once(body, rec)
            tries.append((name, replies, rec, asyncio.create_task(anext(replies))))

        async def drop(t) -> None:
            t[3].cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t[3]
            await t[1].aclose()

        start("first")
        winner, first_piece, failures = None, None, {}
        try:
            done, _ = await asyncio.wait({tries[0][3]}, timeout=self._hedge_s)
            if not done:
                self.hedges += 1
                start("second")
            live = list(tries)
            while live and winner is None:
                done, _ = await asyncio.wait({t[3] for t in live}, return_when=asyncio.FIRST_COMPLETED)
                for t in [t for t in live if t[3] in done]:
                    live.remove(t)
                    try:
                        first_piece = t[3].result()
                    except StopAsyncIteration:
                        failures[t[0]] = None          # an empty reply
                    except LlmError as e:
                        failures[t[0]] = e
                    else:
                        winner = t   # the first with text (in sending order if both at once)
                        break
            for t in tries:
                if t is not winner and not t[3].done():
                    await drop(t)
            if len(tries) > 1:
                self.last_hedge = winner[0] if winner else "none"
                if winner:
                    self.hedge_wins[winner[0]] += 1
            if winner is None:
                error = failures.get("first") or failures.get("second")
                if error:
                    raise error
                return   # empty replies: the session asks again itself (D-017)
            try:
                yield first_piece
                async for piece in winner[1]:
                    yield piece
            finally:
                self._keep(winner[2])
        finally:
            for t in tries:
                if not t[3].done():
                    await drop(t)
                else:
                    await t[1].aclose()

    async def _stream_once(self, body: dict, rec: dict) -> AsyncIterator[str]:
        """One request. Its figures go in `rec` (two may run at once, D-053)."""
        headers = {"Authorization": f"Bearer {self._api_key.get_secret_value()}"}
        sent = time.monotonic()

        try:
            async with self._client.stream(
                "POST", self._url, json=body, headers=headers, timeout=self._timeout
            ) as response:
                rec["remaining"] = response.headers.get("x-ratelimit-remaining-tokens")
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
                        rec["usage"] = usage
                    for choice in chunk.get("choices", []):
                        text = choice.get("delta", {}).get("content")
                        if text:
                            if rec.get("wait") is None:
                                rec["wait"] = time.monotonic() - sent
                            yield text
        except httpx.TimeoutException as e:
            raise LlmError(f"groq timeout ({type(e).__name__})") from None
        except httpx.HTTPError as e:
            raise LlmError(f"groq unreachable ({type(e).__name__})") from None
        except json.JSONDecodeError:
            raise LlmError("groq sent malformed data") from None
