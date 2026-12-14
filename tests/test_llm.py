"""GroqChat against httpx.MockTransport: no network, no tokens."""

import json

import httpx
import pytest
from pydantic import SecretStr

from clinic_voice.llm import GroqChat, LlmError

pytestmark = pytest.mark.anyio

MESSAGES = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]


@pytest.fixture
def anyio_backend():
    return "asyncio"


def sse(*chunks) -> bytes:
    lines = [f"data: {json.dumps(c)}\n\n" if not isinstance(c, str) else f"data: {c}\n\n" for c in chunks]
    return "".join(lines).encode()


def delta(**d):
    return {"choices": [{"delta": d}]}


def make_chat(handler, **kwargs):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return GroqChat(client, SecretStr("gq-test-value"), "qwen/qwen3.8-27b", **kwargs), client


async def collect(chat):
    return [piece async for piece in chat.stream(MESSAGES)]


async def test_streams_only_answer_text_and_sends_right_request():
    seen = {}

    def handler(request: httpx.Request):
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        body = sse(
            delta(role="assistant"),
            delta(reasoning="let me think"),       # never spoken
            delta(content="Sure, "),
            delta(content="what time?"),
            {"choices": [{"delta": {}}], "x_groq": {"usage": {"prompt_tokens": 40, "completion_tokens": 6}}},
            "[DONE]",
        )
        return httpx.Response(200, content=body, headers={"x-ratelimit-remaining-tokens": "7954"})

    chat, client = make_chat(handler)
    assert await collect(chat) == ["Sure, ", "what time?"]
    await client.aclose()

    assert seen["auth"] == "Bearer gq-test-value"
    body = seen["body"]
    assert body["model"] == "qwen/qwen3.8-27b"
    assert body["stream"] is True
    assert body["messages"] == MESSAGES
    assert body["max_completion_tokens"] == 120
    assert body["reasoning_effort"] == "none"
    assert chat.last_usage == {"prompt_tokens": 40, "completion_tokens": 6}
    assert chat.remaining_tokens == "7954"


async def test_reasoning_effort_can_be_left_out():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=sse("[DONE]"))

    chat, client = make_chat(handler, reasoning_effort=None)
    await collect(chat)
    await client.aclose()
    assert "reasoning_effort" not in seen["body"]


async def test_rate_limit_becomes_llm_error_with_retry_after():
    chat, client = make_chat(lambda r: httpx.Response(429, headers={"retry-after": "7"}, content=b"{}"))
    with pytest.raises(LlmError, match="HTTP 429, retry after 7s"):
        await collect(chat)
    await client.aclose()


async def test_timeout_becomes_llm_error():
    def handler(request):
        raise httpx.ReadTimeout("no bytes", request=request)

    chat, client = make_chat(handler)
    with pytest.raises(LlmError, match="timeout"):
        await collect(chat)
    await client.aclose()


async def test_connection_failure_becomes_llm_error():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    chat, client = make_chat(handler)
    with pytest.raises(LlmError, match="unreachable"):
        await collect(chat)
    await client.aclose()


async def test_error_event_mid_stream_becomes_llm_error():
    body = sse(delta(content="Sure"), {"error": {"type": "internal_error", "message": "boom"}})
    chat, client = make_chat(lambda r: httpx.Response(200, content=body))
    pieces = []
    with pytest.raises(LlmError, match="mid-stream: internal_error"):
        async for p in chat.stream(MESSAGES):
            pieces.append(p)
    assert pieces == ["Sure"]  # what arrived before the error is still delivered
    await client.aclose()


async def test_malformed_line_becomes_llm_error():
    chat, client = make_chat(lambda r: httpx.Response(200, content=b"data: {not json\n\n"))
    with pytest.raises(LlmError, match="malformed"):
        await collect(chat)
    await client.aclose()
