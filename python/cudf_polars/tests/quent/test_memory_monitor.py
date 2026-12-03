# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for sampled memory-resource monitoring."""

from __future__ import annotations

import threading
import uuid
from unittest.mock import MagicMock

import pytest

from rapidsmpf.statistics import Statistics

from cudf_polars.quent import _memory_monitor


def test_samples_multiple_resources_on_one_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_thread = threading.Thread
    created_threads: list[threading.Thread] = []

    def make_thread(*args: object, **kwargs: object) -> threading.Thread:
        thread = original_thread(*args, **kwargs)  # type: ignore[arg-type]
        created_threads.append(thread)
        return thread

    monkeypatch.setattr(_memory_monitor.threading, "Thread", make_thread)

    sampled_twice = [threading.Event(), threading.Event()]
    read_counts = [0, 0]
    stats = Statistics(enable=True)
    stats.add_stat("reserve-device-waiting-requests", 5)
    counter_sampled = threading.Event()
    counter_sample_threads = []
    session = MagicMock()
    counter_observer = (
        session.binding_context.rapids_mpf_byte_counter_observer.return_value
    )
    counter = counter_observer.handle.return_value
    worker_id, query_id = uuid.uuid4(), uuid.uuid4()

    def record_sample(*, value: float) -> None:
        assert value == 32
        counter_sample_threads.append(threading.current_thread())
        counter_sampled.set()

    counter.sampled.side_effect = record_sample

    def reader(index: int) -> int:
        read_counts[index] += 1
        if read_counts[index] >= 2:
            sampled_twice[index].set()
        if index == 0 and read_counts[index] == 2:
            stats.add_stat("alloc-device-bytes", 32)
        return index + 1

    with _memory_monitor.memory_resource_sampler(
        {
            uuid.uuid4(): lambda: reader(0),
            uuid.uuid4(): lambda: reader(1),
        },
        interval_s=0.001,
        quent_session=session,
        query_id=query_id,
        worker_id=worker_id,
        statistics=stats,
    ):
        assert all(event.wait(timeout=1) for event in sampled_twice)
        assert counter_sampled.wait(timeout=1)

    assert len(created_threads) == 1
    assert all(count >= 2 for count in read_counts)
    assert counter_sample_threads[0] is created_threads[0]
    assert counter_sample_threads[-1] is threading.current_thread()
    counter.started.assert_called_once_with(
        query=query_id, worker=worker_id, stat_name="alloc-device-bytes"
    )
    counter_observer.handle.assert_called_once_with()
    counter.stopped.assert_called_once_with()


def test_disabled_statistics_are_not_sampled() -> None:
    stats = MagicMock(enabled=False)
    session = MagicMock()
    with _memory_monitor.memory_resource_sampler(
        {uuid.uuid4(): lambda: 1},
        interval_s=60,
        quent_session=session,
        query_id=uuid.uuid4(),
        worker_id=uuid.uuid4(),
        statistics=stats,
    ):
        pass

    stats.copy.assert_not_called()
    session.binding_context.rapids_mpf_byte_counter_observer.assert_not_called()


def test_stops_streams_when_periodic_counter_sample_fails() -> None:
    stats = Statistics(enable=True)
    stats.add_stat("alloc-device-bytes", 32)
    session = MagicMock()
    binding = session.binding_context
    counter = binding.rapids_mpf_byte_counter_observer.return_value.handle.return_value
    memory = binding.memory_resource_occupancy_observer.return_value.handle.return_value
    failed = threading.Event()
    caller = threading.current_thread()

    def sample(*, value: float) -> None:
        if threading.current_thread() is not caller:
            failed.set()
            raise RuntimeError("counter sample failed")

    counter.sampled.side_effect = sample
    with (
        pytest.raises(RuntimeError, match="counter sample failed"),
        _memory_monitor.memory_resource_sampler(
            {uuid.uuid4(): lambda: 1},
            interval_s=0.001,
            quent_session=session,
            query_id=uuid.uuid4(),
            worker_id=uuid.uuid4(),
            statistics=stats,
        ),
    ):
        assert failed.wait(timeout=1)

    counter.stopped.assert_called_once_with()
    assert counter.sampled.call_count == 2
    memory.stopped.assert_called_once_with()


def test_stops_started_metrics_when_a_later_reader_fails() -> None:
    first_metric = MagicMock()
    session = MagicMock()
    observer = session.binding_context.memory_resource_occupancy_observer.return_value
    observer.handle.return_value = first_metric
    first_resource_id = uuid.uuid4()
    query_id = uuid.uuid4()

    def fail() -> int:
        raise RuntimeError("host reader failed")

    with (
        pytest.raises(RuntimeError, match="host reader failed"),
        _memory_monitor.memory_resource_sampler(
            {
                first_resource_id: lambda: 1,
                uuid.uuid4(): fail,
            },
            interval_s=0.1,
            quent_session=session,
            query_id=query_id,
            worker_id=uuid.uuid4(),
        ),
    ):
        pytest.fail("sampler startup should fail")

    first_metric.started.assert_called_once_with(
        query=query_id, memory=first_resource_id
    )
    first_metric.sampled.assert_called_once_with(value=1)
    first_metric.stopped.assert_called_once_with()


def test_does_not_join_thread_when_start_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = [MagicMock(), MagicMock()]
    session = MagicMock()
    observer = session.binding_context.memory_resource_occupancy_observer.return_value
    observer.handle.side_effect = metrics
    stats = Statistics(enable=True)
    stats.add_stat("alloc-device-bytes", 32)
    counter = session.binding_context.rapids_mpf_byte_counter_observer.return_value.handle.return_value
    thread = MagicMock()
    thread.start.side_effect = RuntimeError("thread start failed")
    monkeypatch.setattr(
        _memory_monitor.threading, "Thread", MagicMock(return_value=thread)
    )

    with (
        pytest.raises(RuntimeError, match="thread start failed"),
        _memory_monitor.memory_resource_sampler(
            {
                uuid.uuid4(): lambda: 1,
                uuid.uuid4(): lambda: 2,
            },
            interval_s=0.1,
            quent_session=session,
            query_id=uuid.uuid4(),
            worker_id=uuid.uuid4(),
            statistics=stats,
        ),
    ):
        pytest.fail("sampler startup should fail")

    thread.join.assert_not_called()
    for metric in metrics:
        metric.stopped.assert_called_once_with()
    counter.sampled.assert_called_once_with(value=32)
    counter.stopped.assert_called_once_with()
