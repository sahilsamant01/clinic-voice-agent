"""GroqChat against httpx.MockTransport: no network, no tokens."""

import json

import httpx
import pytest
from pydantic import SecretStr

from clinic_voice.llm import GroqChat, LlmError, groq_summary, groq_times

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


async def test_reply_format_is_sent_only_when_set():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, content=sse("[DONE]"))

    fmt = {"type": "json_schema", "json_schema": {"name": "reply", "strict": True, "schema": {}}}
    chat, client = make_chat(handler, response_format=fmt)
    await collect(chat)
    plain, client2 = make_chat(handler)
    await collect(plain)
    await client.aclose(); await client2.aclose()
    assert seen[0]["response_format"] == fmt and "response_format" not in seen[1]


def test_app_asks_groq_for_the_json_reply(monkeypatch):
    # D-021: the live client must send the reply schema (off: plain text).
    from clinic_voice import app as app_module
    from clinic_voice.config import Settings
    from clinic_voice.facts import REPLY_SCHEMA

    monkeypatch.setattr(app_module.app.state, "http", None, raising=False)
    on = app_module.groq_factory(Settings(groq_api_key="gq-test-value", deepgram_api_key="dg-test-value"))
    off = app_module.groq_factory(Settings(groq_api_key="gq-test-value", deepgram_api_key="dg-test-value",
                                           llm_json_reply=False))
    assert on._response_format == {"type": "json_schema", "json_schema": REPLY_SCHEMA}
    assert off._response_format is None


async def test_error_mid_stream_keeps_groqs_code():
    # D-021: Groq rejects a reply that fails the JSON schema mid-stream.
    def handler(request):
        return httpx.Response(200, content=sse(
            {"error": {"type": "invalid_request_error", "code": "json_validate_failed",
                       "failed_generation": "Happy"}}))

    chat, client = make_chat(handler)
    with pytest.raises(LlmError) as e:
        await collect(chat)
    await client.aclose()
    assert e.value.code == "json_validate_failed"
    assert "json_validate_failed" in str(e.value) and "Happy" not in str(e.value)  # never the words


async def test_rate_limit_keeps_code_and_wait():
    def handler(request):
        return httpx.Response(429, headers={"retry-after": "239"})

    chat, client = make_chat(handler)
    with pytest.raises(LlmError) as e:
        await collect(chat)
    await client.aclose()
    assert e.value.code == "rate_limited" and e.value.retry_after_s == 239.0


async def test_rate_limit_without_a_wait_header():
    chat, client = make_chat(lambda request: httpx.Response(429))
    with pytest.raises(LlmError) as e:
        await collect(chat)
    await client.aclose()
    assert e.value.code == "rate_limited" and e.value.retry_after_s is None


async def test_other_http_errors_are_not_rate_limits():
    chat, client = make_chat(lambda request: httpx.Response(503, headers={"retry-after": "5"}))
    with pytest.raises(LlmError) as e:
        await collect(chat)
    await client.aclose()
    assert e.value.code is None


async def test_plain_request_leaves_out_the_reply_format():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, content=sse("[DONE]"))

    fmt = {"type": "json_schema", "json_schema": {"name": "reply", "strict": True, "schema": {}}}
    chat, client = make_chat(handler, response_format=fmt)
    [piece async for piece in chat.stream(MESSAGES, plain=True)]
    await collect(chat)
    await client.aclose()
    assert "response_format" not in seen[0] and seen[1]["response_format"] == fmt


# --- D-033: where the model's time goes ---

def test_groq_times_in_ms_with_network_as_what_groq_did_not_spend():
    usage = {"queue_time": 0.052, "prompt_time": 0.0007, "completion_time": 0.4004, "total_time": 0.4011}
    assert groq_times(usage, 0.5) == {"queue": 52, "prompt": 1, "completion": 400, "total": 401,
                                      "wait": 500, "net": 47}


@pytest.mark.parametrize("usage, wait", [(None, None), ({}, 0.5), ({"queue_time": 0.1}, 0.5),
                                         ({"queue_time": "0.1", "total_time": True}, 0.5)])
def test_groq_times_missing_or_odd_figures_are_none(usage, wait):
    t = groq_times(usage, wait)
    assert t["net"] is None and t["total"] is None
    assert t["wait"] == (None if wait is None else 500)


def test_groq_summary_p50_and_max_skipping_missing():
    rows = [groq_times({"queue_time": q, "total_time": 0.3}, w) for q, w in ((0.1, 0.5), (0.3, 0.9), (0.2, 0.6))]
    rows.append(groq_times(None, None))
    s = groq_summary(rows)
    assert s["n"] == 4
    assert (s["queue_p50"], s["queue_max"]) == (200, 300)
    assert (s["wait_p50"], s["wait_max"]) == (600, 900)
    assert (s["net_p50"], s["net_max"]) == (100, 300)
    assert "prompt_p50" not in s


def test_groq_summary_of_no_replies():
    assert groq_summary([]) == {"n": 0}


async def test_wait_is_measured_to_first_text_and_reset_each_request():
    def handler(request):
        return httpx.Response(200, content=sse(delta(role="assistant"), delta(content="Hi"), "[DONE]"))

    chat, client = make_chat(handler)
    assert chat.last_wait_s is None
    await collect(chat)
    assert chat.last_wait_s is not None and 0 <= chat.last_wait_s < 1

    def empty(request):
        return httpx.Response(200, content=sse(delta(role="assistant"), "[DONE]"))

    chat._client = httpx.AsyncClient(transport=httpx.MockTransport(empty))
    await collect(chat)
    assert chat.last_wait_s is None  # no text, no wait; the old one is not kept
    await client.aclose()
    await chat._client.aclose()
