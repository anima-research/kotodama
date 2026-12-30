"""Bounded, ordered delivery to a scheduler that merges metrics by job, step and key."""
from __future__ import annotations

import logging
import math
import os
import threading
from collections import deque
from itertools import islice
from time import monotonic
from typing import Any

logger = logging.getLogger(__name__)
_BATCH = 500
_GATHER_SECONDS = .1
_BACKOFF = (.25, .5, 1., 2.)
Packet = tuple[int | None, dict[str, Any]]


class MetricDelivery:
    """A single daemon owns HTTP and retries. Only producers and acknowledgements mutate the queue.

    Keep in-flight entries in the bound until the server accepts or refuses them. A new reading
    for a step being sent goes to the back, so its newer values cannot be erased by an old response.
    """

    def __init__(self, job: str, prefix: str, capacity: int) -> None:
        self.pid = os.getpid()
        url = os.environ.get("KOTODAMA_SCHEDULER_URL")
        if not url:
            logger.warning("KOTODAMA_SCHEDULER_URL is unset. The local scheduler address only works on its host.")
        self._url = (url or "http://127.0.0.1:7000").rstrip("/").removesuffix("/api/v1")
        self._path = f"/api/v1/jobs/{job}"
        self._counter = (prefix + "/" if prefix else "") + "telemetry/dropped_posts"
        self._capacity = capacity
        self._queue: deque[Packet] = deque()
        self._condition = threading.Condition()
        self._closed = False
        self._flushing = 0
        self._dropped = self._reported = 0
        self._last_drop_step: int | None = None
        self._recent: deque[int | None] = deque(maxlen=8)
        self._legacy = False
        self._client: Any = None
        self._thread = threading.Thread(target=self._run, daemon=True, name="hm_log")
        self._thread.start()

    def _lost(self, step: int | None) -> None:
        self._dropped += 1
        self._recent.append(step)
        if step is not None:
            self._last_drop_step = step

    def _summary(self) -> str:
        steps = ", ".join("config" if step is None else str(step) for step in self._recent)
        return f"Scheduler telemetry dropped {self._dropped} posts (recent steps: {steps})"

    def put_nowait(self, item: Packet) -> None:
        """Enqueue without waiting for a request, a retry, or queue space."""
        with self._condition:
            if len(self._queue) >= self._capacity or self._closed:
                self._lost(item[0])
            else:
                self._queue.append(item)
            self._condition.notify_all()

    def _pending(self) -> bool:
        return bool(self._queue) or self._dropped != self._reported

    def flush(self, timeout: float) -> bool:
        """Wait only for the caller's deadline. A timed-out flush does not discard pending posts."""
        deadline = monotonic() + max(0., timeout)
        with self._condition:
            self._flushing += 1
            self._condition.notify_all()
            try:
                return self._condition.wait_for(lambda: not self._pending(), timeout=max(0., deadline - monotonic()))
            finally:
                self._flushing -= 1

    def close(self, timeout: float = 30.) -> None:
        """Report permanent losses and unacknowledged entries independently at process exit."""
        if os.getpid() != self.pid or self._closed:
            return
        self.flush(timeout)
        with self._condition:
            self._closed = True
            pending = len(self._queue)
            recent = [k for k, _ in islice(self._queue, 8)]
            missing = self._dropped != self._reported
            summary = self._summary() if self._dropped else ""
            self._condition.notify_all()
        if summary:
            logger.warning("%s", summary)
        if pending or missing:
            logger.warning("Scheduler shutdown with %d unacknowledged posts (first steps: %s), "
                           "drop counter pending=%s", pending, recent, missing)

    def _take(self, limit: int) -> tuple[list[Packet], int, int | None]:
        with self._condition:
            self._condition.wait_for(lambda: self._closed or self._pending())
            if self._queue and self._queue[0][0] is not None:
                self._condition.wait_for(lambda: self._closed or self._flushing or len(self._queue) >= limit,
                                         timeout=_GATHER_SECONDS)
            if self._closed:
                return [], 0, None
            batch = []
            for item in islice(self._queue, limit):
                if item[0] is None and batch:
                    break
                batch.append(item)
                if item[0] is None:
                    break
            unreported = self._dropped if self._reported != self._dropped else 0
            return batch, unreported, self._last_drop_step

    def _post(self, batch: list[Packet], drops: int, dropped_step: int | None) -> int:
        if batch and batch[0][0] is None:
            endpoint, body = "config", {"config": batch[0][1]}
        else:
            merged: dict[int, dict[str, float | None]] = {}
            for step, values in batch:
                assert step is not None
                point = merged.setdefault(step, {})
                for key, value in values.items():
                    number = float(value)
                    point[key] = number if math.isfinite(number) else None
            if drops:
                step = next(reversed(merged), dropped_step)
                if step is None:  # only a config was lost, with no metric step to annotate
                    return 204
                merged.setdefault(step, {})[self._counter] = float(drops)
            points = [{"step": k, "metrics": v} for k, v in merged.items()]
            endpoint, body = ("metrics", points[0]) if self._legacy else ("metrics/batch", {"points": points})
        if self._client is None:
            import httpx
            self._client = httpx.Client(base_url=self._url, timeout=5)
        return self._client.post(f"{self._path}/{endpoint}", json=body).status_code

    def _run(self) -> None:
        try:
            self._deliver()
        finally:
            if self._client is not None:
                try:
                    self._client.close()
                except Exception as exc:
                    logger.warning("Scheduler connection close failed (%s)", type(exc).__name__)

    def _deliver(self) -> None:
        limit, failures, warned = _BATCH, 0, 0
        while True:
            batch, drops, dropped_step = self._take(limit)
            if self._closed:
                return
            is_config = bool(batch and batch[0][0] is None)
            if drops > warned:
                with self._condition:
                    msg = self._summary()
                logger.warning("%s", msg)
                warned = drops
            try:
                code = self._post(batch, drops, dropped_step)
                message = f"HTTP {code}"
            except (ValueError, TypeError, OverflowError, ImportError) as exc:
                code, message = 400, type(exc).__name__
            except Exception as exc:
                # Transport failures may include the URL and credentials in their text.
                code, message = 503, type(exc).__name__
            if not self._legacy and not is_config and code in (404, 405, 501):
                logger.warning("Scheduler batch API unavailable (%s), using single metric posts", message)
                self._legacy = True
                limit = 1
                continue
            if code in (408, 429) or 500 <= code < 600:
                if failures == 0:
                    logger.warning("Scheduler unavailable (%s), retaining telemetry for retry", message)
                delay = _BACKOFF[min(failures, len(_BACKOFF) - 1)]
                failures += 1
                with self._condition:
                    self._condition.wait_for(lambda: self._closed, timeout=delay)
                continue
            failures = 0
            if code in (400, 413, 422) and len(batch) > 1:
                # Isolate a rejected payload so its neighbors can still arrive.
                limit = max(1, len(batch) // 2)
                continue
            limit = 1 if self._legacy else _BATCH
            accepted = 200 <= code < 300
            with self._condition:
                for _ in batch:
                    step, _values = self._queue.popleft()
                    if not accepted:
                        self._lost(step)
                if drops and not is_config and (accepted or not batch):
                    self._reported = drops
                if not accepted:
                    msg = self._summary()
                    warned = self._dropped
                self._condition.notify_all()
            if not accepted:
                logger.warning("Scheduler refused %s (%s). %s", "post" if batch else "drop counter", message, msg)
