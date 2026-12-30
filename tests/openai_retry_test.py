import json
import types

import httpx
import openai
import pytest

import linktransformer.utils as utils_mod


def _make_send(responses):
    """Build a fake httpx.Client.send that replays ``responses`` per user message.

    ``responses`` maps the user message text to a list of (status, body) pairs.
    The last pair for a text repeats when the text is sent again.
    """
    seen = []

    def send(self, request, **kwargs):
        row = json.loads(request.content)["messages"][-1]["content"]
        seen.append(row)
        plan = responses[row]
        status, body = plan.pop(0) if len(plan) > 1 else plan[0]
        return httpx.Response(status, request=request, json=body)

    return send, seen


def _ok(content="Yes", tokens=2):
    return (
        200,
        {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "mock",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": tokens},
        },
    )


def _err(status, message="invalid input"):
    return (status, {"error": {"message": message, "type": "invalid_request_error", "code": None}})


def test_permanent_400_raises_immediately_and_does_not_skip_row(monkeypatch):
    send, seen = _make_send({"bad": [_err(400)], "good": [_ok()]})
    waits = []
    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setattr(utils_mod, "time", types.SimpleNamespace(sleep=waits.append, time=utils_mod.time.time))

    with pytest.raises(openai.BadRequestError) as excinfo:
        utils_mod.predict_rows_with_openai(
            ["bad", "good"], model="mock", openai_key="offline",
            openai_topic="test", openai_params={},
        )

    assert excinfo.value.status_code == 400
    # The bad row is not retried and the second row is never reached.
    assert seen == ["bad"]
    assert waits == []


def test_permanent_client_error_on_later_row_propagates(monkeypatch):
    send, seen = _make_send({"first": [_ok()], "second": [_err(401, "bad key")]})
    waits = []
    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setattr(utils_mod, "time", types.SimpleNamespace(sleep=waits.append, time=utils_mod.time.time))

    with pytest.raises(openai.AuthenticationError):
        utils_mod.predict_rows_with_openai(
            ["first", "second"], model="mock", openai_key="offline",
            openai_topic="test", openai_params={},
        )

    assert seen == ["first", "second"]
    assert waits == []


def test_transient_503_then_success_retries_and_returns_label(monkeypatch):
    send, seen = _make_send({"flaky": [_err(503, "overloaded"), _ok("Yes")]})
    waits = []
    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setattr(utils_mod, "time", types.SimpleNamespace(sleep=waits.append, time=utils_mod.time.time))

    labels = utils_mod.predict_rows_with_openai(
        ["flaky"], model="mock", openai_key="offline",
        openai_topic="test", openai_params={},
    )

    assert labels == [1]
    assert seen == ["flaky", "flaky"]
    assert waits == [15]


def test_transient_error_after_last_attempt_is_raised_without_extra_sleep(monkeypatch):
    send, seen = _make_send({"down": [_err(500, "server error")]})
    waits = []
    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setattr(utils_mod, "time", types.SimpleNamespace(sleep=waits.append, time=utils_mod.time.time))

    with pytest.raises(openai.InternalServerError) as excinfo:
        utils_mod.predict_rows_with_openai(
            ["down", "next"], model="mock", openai_key="offline",
            openai_topic="test", openai_params={}, max_retries=3,
        )

    assert excinfo.value.status_code == 500
    # max_retries=3 attempts, 2 sleeps between them, no sleep after the last failure,
    # and the next row is never classified.
    assert seen == ["down", "down", "down"]
    assert waits == [15, 30]


def test_transient_rate_limit_is_retried(monkeypatch):
    send, seen = _make_send({"busy": [_err(429, "rate limited"), _ok("No")]})
    waits = []
    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setattr(utils_mod, "time", types.SimpleNamespace(sleep=waits.append, time=utils_mod.time.time))

    labels = utils_mod.predict_rows_with_openai(
        ["busy"], model="mock", openai_key="offline",
        openai_topic="test", openai_params={},
    )

    assert labels == [0]
    assert seen == ["busy", "busy"]
    assert waits == [15]
