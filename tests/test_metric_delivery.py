"""Network failures must not stall training or erase counter evidence."""
from __future__ import annotations

import json
import logging
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from kotodama.training import train as tr


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr(tr, "_hm_job_id", "test-run")
    monkeypatch.setattr(tr, "_hm_prefix", "left")
    monkeypatch.setattr(tr, "_hm_queue", None)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("KOTODAMA_SCHEDULER_URL", "https://test.invalid/api/v1")
    sent = []
    responses = []

    class Fake:
        def __init__(self, base_url, timeout):
            self.root = base_url.rstrip("/")
            assert timeout <= 5

        def post(self, path, json):
            sent.append((self.root + path, json, threading.get_ident()))
            action = responses.pop(0) if responses else 200
            if isinstance(action, Exception):
                raise action
            return SimpleNamespace(status_code=action)

        def close(self):
            pass

    monkeypatch.setattr(httpx, "Client", Fake)
    yield sent, responses
    if hasattr(tr._hm_queue, "close"):
        tr._hm_queue.close(timeout=1)


def records(sent):
    return [row for path, body, _ in sent if path.endswith("/metrics/batch") for row in body["points"]]


def test_retry_keeps_order_and_merges_same_step(session):
    sent, responses = session
    responses.extend([httpx.ConnectError("connection refused"), 503, 429])
    tr.hm_log(1240, loss=2., absent=None)
    tr.hm_log(1240, norm=.2)
    tr.hm_log(1250, loss=1.)
    tr.hm_flush(timeout=8)
    assert len(sent) >= 4
    assert all(s[2] != threading.get_ident() for s in sent)
    assert {path for path, _, _ in sent} == {"https://test.invalid/api/v1/jobs/test-run/metrics/batch"}
    assert records(sent[3:]) == [
        {"step":1240, "metrics":{"left/loss":2., "left/norm":.2}},
        {"step":1250, "metrics":{"left/loss":1.}},
    ]


def test_metrics_follow_successful_config_after_reconnect(session):
    sent, responses = session
    responses.extend([503, 200])
    tr.hm_config({"width":123, "token":"sensitive"})
    tr.hm_log(0, loss=1.)
    tr.hm_flush(timeout=5)
    assert [path.rsplit("/", 1)[1] for path, _, _ in sent] == ["config", "config", "batch"]
    assert sent[0][1] == sent[1][1] == {"config":{"width":123}}
    assert all(x[2] != threading.get_ident() for x in sent)


def test_unsupported_batch_api_uses_single_endpoint(session):
    sent, responses = session
    responses.append(405)
    tr.hm_log(3, loss=1.)
    tr.hm_log(4, loss=2.)
    tr.hm_flush(timeout=3)
    assert sent[0][0].endswith("/metrics/batch")
    assert [body["step"] for url, body, _ in sent if url.endswith("/metrics")] == [3,4]


def test_nonfinite_number_does_not_poison_an_entire_point(session):
    sent, _ = session
    tr.hm_log(11, a=2., b=float("inf"), c=float("nan"), d=None)
    tr.hm_flush(timeout=3)
    json.dumps(sent, allow_nan=False)
    assert records(sent)[0]["metrics"] == {"left/a":2.,"left/b":None,"left/c":None}


def test_permanent_refusal_is_counted_and_included_in_summary(session, caplog):
    sent, responses = session
    caplog.set_level(logging.WARNING)
    responses.append(403)
    tr.hm_log(87, loss=2.)
    tr.hm_flush(timeout=3)
    assert sum("left/loss" in point["metrics"] for point in records(sent)) == 1
    assert any(x["metrics"].get("left/telemetry/dropped_posts")==1 for x in records(sent))
    assert "87" in caplog.text and "403" in caplog.text
    assert "test.invalid" not in caplog.text


def test_flush_is_bounded_while_request_is_in_flight(session, monkeypatch):
    sent, _ = session
    gate, started = threading.Event(), threading.Event()
    send = httpx.Client.post
    def block(self, path, json):
        started.set()
        assert gate.wait(3)
        return send(self, path, json)
    monkeypatch.setattr(httpx.Client, "post", block)
    tr.hm_log(1, loss=5.)
    try:
        assert started.wait(2)
        start = time.monotonic()
        tr.hm_log(1, loss=3., later=True)
        tr.hm_flush(timeout=.025)
        assert time.monotonic()-start < 1.
    finally:
        gate.set()
    tr.hm_flush(timeout=3)
    assert [x["metrics"]["left/loss"] for x in records(sent)] == [5.,3.]


def test_overflow_keeps_the_original_updates_visible(session, monkeypatch, caplog):
    sent, _ = session
    caplog.set_level(logging.WARNING)
    monkeypatch.setattr(tr, "_HM_QUEUE_MAX", 2)
    gate, waiting = threading.Event(), threading.Event()
    send = httpx.Client.post
    def block(self, path, json):
        waiting.set()
        assert gate.wait(3)
        return send(self, path, json)
    monkeypatch.setattr(httpx.Client, "post", block)
    tr.hm_log(11, loss=2.)
    try:
        assert waiting.wait(2)
        for step in range(12,16):
            tr.hm_log(step, loss=2.)
    finally:
        gate.set()
    tr.hm_flush(timeout=3)
    assert [row["step"] for row in records(sent) if "left/loss" in row["metrics"]] == [11,12]
    assert records(sent)[-1]["metrics"]["left/telemetry/dropped_posts"] == 3
    assert "dropped 3" in caplog.text

def test_rejected_point_cannot_sink_its_neighbors(session, monkeypatch):
    sent, _ = session
    post = httpx.Client.post

    def validate(self, path, json):
        answer = post(self, path, json)
        if any("left/broken" in row["metrics"] for row in json["points"]):
            answer.status_code = 422
        return answer

    monkeypatch.setattr(httpx.Client, "post", validate)
    tr.hm_log(55, loss=1.)
    tr.hm_log(56, broken=99.)
    tr.hm_log(57, loss=2.)
    tr.hm_flush(timeout=4)
    valid = [post for post in sent if not any("left/broken" in row["metrics"] for row in post[1]["points"])]
    assert [p["step"] for p in records(valid) if "left/loss" in p["metrics"]] == [55, 57]
    assert records(valid)[-1]["metrics"]["left/telemetry/dropped_posts"] == 1


def test_refused_summary_never_recurses(session, caplog):
    sent, responses = session
    responses.extend([403, 403, 403])
    tr.hm_log(21, loss=1.)
    tr.hm_flush(timeout=2)
    assert len(sent) == 2
    assert "refused drop counter" in caplog.text


def test_unconfigured_host_is_visible_and_nonzero_ranks_do_not_send(session, monkeypatch, caplog):
    sent, _ = session
    monkeypatch.delenv("KOTODAMA_SCHEDULER_URL")
    monkeypatch.setenv("RANK", "4")
    tr.hm_config({"seed": 46})
    tr.hm_log(6, loss=2.)
    assert tr._hm_queue is None
    monkeypatch.setenv("RANK", "0")
    tr.hm_log(7, corrected=True)
    tr.hm_flush(timeout=2)
    assert len(sent) == 1
    assert "KOTODAMA_SCHEDULER_URL" in caplog.text


def test_timeout_reports_unconfirmed_posts_without_secrets(session, caplog, monkeypatch):
    sent, _ = session
    started = threading.Event()

    def outage(self, path, json):
        started.set()
        raise httpx.ConnectError("sensitive endpoint")

    monkeypatch.setattr(httpx.Client, "post", outage)
    tr.hm_log(95, loss=1.)
    assert started.wait(2)
    q = tr._hm_queue
    assert q is not None
    q.close(timeout=.03)
    assert "1 unacknowledged" in caplog.text and "95" in caplog.text
    assert "sensitive endpoint" not in caplog.text


def test_thread_limit_is_a_logged_telemetry_failure(session, monkeypatch, caplog):
    def fail(self):
        raise RuntimeError("no more threads")

    monkeypatch.setattr(threading.Thread, "start", fail)
    tr.hm_log(73, loss=2.)
    assert "dropping post at 73" in caplog.text
    assert tr._hm_queue is None
