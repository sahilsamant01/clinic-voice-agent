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


# D-035: a reply with no text by the deadline is asked once more.

import asyncio  # noqa: E402


def slow_sse(delay_s, *chunks):
    """A stream that waits delay_s before sending `chunks`."""
    async def body():
        await asyncio.sleep(delay_s)
        yield sse(*chunks)
    return body()


# --- D-053: a slow request gets a second one; both kept, the first to answer wins ---

def requests(*plan):
    """Request i follows plan[i]: a delay in seconds before it answers "r<i+1>"
    (with usage), or ("error", delay) for a mid-stream Groq error after the
    delay, or ("empty", delay), or ("429",). Records which requests were
    closed before finishing (cancelled)."""
    seen, closed = [], set()

    def handler(request):
        seen.append(json.loads(request.content))
        i = len(seen) - 1
        step = plan[i] if i < len(plan) else 0.0
        if step == ("429",):
            return httpx.Response(429, headers={"retry-after": "7"})

        async def body():
            finished = False
            try:
                kind, delay = step if isinstance(step, tuple) else ("text", step)
                await asyncio.sleep(delay)
                if kind == "error":
                    yield sse({"error": {"type": "invalid_request_error", "code": "json_validate_failed"}})
                elif kind == "empty":
                    yield sse(delta(role="assistant"), "[DONE]")
                else:
                    yield sse(delta(content=f"r{i + 1}"),
                              {"choices": [{"delta": {}}], "x_groq": {"usage": {"completion_tokens": i + 1}}},
                              "[DONE]")
                finished = True
            finally:
                if not finished:
                    closed.add(i + 1)
        return httpx.Response(200, headers={"x-ratelimit-remaining-tokens": str(7000 + i)}, content=body())
    return handler, seen, closed


async def test_a_stuck_request_gets_a_second_which_answers():
    handler, seen, closed = requests(5.0, 0.0)
    chat, client = make_chat(handler, hedge_s=0.1)
    assert chat.hedges == 0 and chat.last_hedge is None
    pieces = []
    async for piece in chat.stream(MESSAGES):
        if not pieces:
            assert closed == {1}   # cancelled before the first piece is used, not at the end
        pieces.append(piece)
    assert pieces == ["r2"]
    assert len(seen) == 2 and seen[0] == seen[1]      # the same request again
    assert closed == {1}                              # the stuck one is cancelled
    assert (chat.hedges, chat.hedge_wins, chat.last_hedge) == (1, {"first": 0, "second": 1}, "second")
    # D-033's figures are the answering request's own
    assert chat.last_usage == {"completion_tokens": 2} and chat.remaining_tokens == "7001"
    assert chat.last_wait_s is not None and chat.last_wait_s < 0.1
    await client.aclose()


async def test_a_first_request_a_little_late_is_kept_and_used():
    # The point of D-053: the old retry threw this one away just before it answered.
    handler, seen, closed = requests(0.15, 0.5)
    chat, client = make_chat(handler, hedge_s=0.1)
    async for piece in chat.stream(MESSAGES):
        assert piece == "r1" and closed == {2}   # the second is cancelled at once
    assert len(seen) == 2 and closed == {2}
    assert (chat.hedge_wins, chat.last_hedge) == ({"first": 1, "second": 0}, "first")
    assert chat.last_usage == {"completion_tokens": 1} and chat.remaining_tokens == "7000"
    await client.aclose()


async def test_a_fast_reply_sends_no_second_request():
    handler, seen, closed = requests(0.0)
    chat, client = make_chat(handler, hedge_s=0.1)
    assert await collect(chat) == ["r1"]
    assert len(seen) == 1 and chat.hedges == 0 and chat.last_hedge is None and not closed
    await client.aclose()


async def test_the_second_request_is_never_hedged_itself():
    handler, seen, closed = requests(5.0, 0.3)
    chat, client = make_chat(handler, hedge_s=0.1)
    assert await collect(chat) == ["r2"]
    assert len(seen) == 2 and chat.hedges == 1
    await client.aclose()


async def test_a_failed_second_request_leaves_the_first_to_answer():
    handler, seen, closed = requests(0.3, ("429",))
    chat, client = make_chat(handler, hedge_s=0.1)
    assert await collect(chat) == ["r1"]
    assert len(seen) == 2 and chat.last_hedge == "first"
    await client.aclose()


async def test_a_first_request_failing_after_the_hedge_leaves_the_second():
    handler, seen, closed = requests(("error", 0.15), 0.3)
    chat, client = make_chat(handler, hedge_s=0.1)
    assert await collect(chat) == ["r2"]
    assert chat.last_hedge == "second"
    await client.aclose()


async def test_both_failing_raise_the_first_requests_error():
    handler, seen, closed = requests(("error", 0.15), ("429",))
    chat, client = make_chat(handler, hedge_s=0.1)
    with pytest.raises(LlmError) as e:
        await collect(chat)
    assert e.value.code == "json_validate_failed"   # the session's plain fallback still applies (D-021)
    assert len(seen) == 2 and chat.last_hedge == "none" and chat.hedge_wins == {"first": 0, "second": 0}
    await client.aclose()


async def test_both_empty_give_an_empty_reply():
    handler, seen, closed = requests(("empty", 0.15), ("empty", 0.0))
    chat, client = make_chat(handler, hedge_s=0.1)
    assert await collect(chat) == []                 # the session asks again itself (D-017)
    assert len(seen) == 2 and chat.last_hedge == "none"
    await client.aclose()


async def test_an_empty_second_reply_leaves_the_first_to_answer():
    handler, seen, closed = requests(0.3, ("empty", 0.0))
    chat, client = make_chat(handler, hedge_s=0.1)
    assert await collect(chat) == ["r1"]
    await client.aclose()


async def test_an_error_before_the_hedge_time_sends_no_second_request():
    handler, seen, closed = requests(("429",))
    chat, client = make_chat(handler, hedge_s=0.1)
    with pytest.raises(LlmError, match="429"):
        await collect(chat)
    assert len(seen) == 1 and chat.hedges == 0
    await client.aclose()


async def test_an_empty_reply_before_the_hedge_time_sends_no_second_request():
    handler, seen, closed = requests(("empty", 0.0))
    chat, client = make_chat(handler, hedge_s=0.1)
    assert await collect(chat) == []
    assert len(seen) == 1 and chat.hedges == 0
    await client.aclose()


async def test_the_hedge_time_is_only_for_the_first_text():
    # A pause after the first text is writing, not waiting: never hedged.
    async def pausing_body():
        yield sse(delta(content="Hi"))
        await asyncio.sleep(0.3)
        yield sse(delta(content=" there"), "[DONE]")

    seen = []

    def pausing(request):
        seen.append(1)
        return httpx.Response(200, content=pausing_body())

    chat, client = make_chat(pausing, hedge_s=0.1)
    assert await collect(chat) == ["Hi", " there"]
    assert len(seen) == 1 and chat.hedges == 0
    await client.aclose()


async def test_text_free_chunks_do_not_count_as_the_first_text():
    # Groq sends a role chunk before any words: the hedge time still runs.
    seen = []

    def handler(request):
        seen.append(1)
        if len(seen) == 1:
            async def body():
                yield sse(delta(role="assistant"))
                await asyncio.sleep(5.0)
                yield sse(delta(content="late"), "[DONE]")
            return httpx.Response(200, content=body())
        return httpx.Response(200, content=sse(delta(role="assistant"), delta(content="Hi"), "[DONE]"))

    chat, client = make_chat(handler, hedge_s=0.1)
    assert await collect(chat) == ["Hi"]
    assert len(seen) == 2
    await client.aclose()


async def test_hedge_time_zero_turns_it_off():
    handler, seen, closed = requests(0.3)
    chat, client = make_chat(handler, hedge_s=0)
    assert await collect(chat) == ["r1"]
    assert len(seen) == 1 and chat.hedges == 0
    assert chat.last_usage == {"completion_tokens": 1} and chat.remaining_tokens == "7000"
    await client.aclose()


async def test_last_hedge_is_reset_each_request():
    handler, seen, closed = requests(5.0, 0.0)
    chat, client = make_chat(handler, hedge_s=0.1)
    await collect(chat)
    assert chat.last_hedge == "second"
    await collect(chat)  # the third request answers at once
    assert chat.last_hedge is None and chat.hedges == 1
    await client.aclose()


async def test_a_cancelled_caller_before_the_hedge_time_sends_no_second_request():
    # A discarded hidden reply (D-015) must not leave a request behind.
    handler, seen, closed = requests(5.0, 0.0)
    chat, client = make_chat(handler, hedge_s=0.2)
    task = asyncio.create_task(collect(chat))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.3)
    assert len(seen) == 1 and chat.hedges == 0 and closed == {1}
    await client.aclose()


async def test_a_cancelled_caller_after_the_hedge_time_cancels_both():
    handler, seen, closed = requests(5.0, 5.0)
    chat, client = make_chat(handler, hedge_s=0.05)
    task = asyncio.create_task(collect(chat))
    await asyncio.sleep(0.15)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(seen) == 2 and closed == {1, 2}
    await client.aclose()


def test_app_passes_the_hedge_time(monkeypatch):
    from clinic_voice import app as app_module
    from clinic_voice.config import Settings

    monkeypatch.setattr(app_module.app.state, "http", None, raising=False)
    keys = {"groq_api_key": "gq-test-value", "deepgram_api_key": "dg-test-value"}
    assert app_module.groq_factory(Settings(**keys))._hedge_s == 0.7
    assert app_module.groq_factory(Settings(**keys, llm_hedge_s=0))._hedge_s == 0


async def test_when_both_answer_at_once_the_first_sent_is_used():
    # Both wait for one signal, so their first text arrives together.
    go, seen, closed = asyncio.Event(), [], set()

    def handler(request):
        seen.append(1)
        n = len(seen)

        async def body():
            await go.wait()
            yield sse(delta(content=f"r{n}"), "[DONE]")
        return httpx.Response(200, content=body())

    chat, client = make_chat(handler, hedge_s=0.05)
    task = asyncio.create_task(collect(chat))
    await asyncio.sleep(0.15)   # both sent
    go.set()
    assert await task == ["r1"] and chat.last_hedge == "first"
    await client.aclose()
