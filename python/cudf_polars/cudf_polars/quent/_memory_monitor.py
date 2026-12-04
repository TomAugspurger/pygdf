# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Background sampling of memory occupancy and RapidsMPF byte counters."""

from __future__ import annotations

import contextlib
import threading
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable, Iterator, Mapping

    import cudf_polars_quent as quent_bindings

    from rapidsmpf.statistics import Statistics

    from cudf_polars.quent._runtime import QuentSession

__all__ = ["memory_resource_sampler"]


class _CounterHandle(Protocol):
    def started(self, *, query: uuid.UUID, worker: uuid.UUID) -> None: ...
    def sampled(self, *, value: float) -> None: ...
    def stopped(self) -> None: ...


_BYTE_COUNTER_OBSERVERS: dict[
    str, Callable[[quent_bindings.Context], _CounterHandle]
] = {
    "alloc-device-bytes": lambda ctx: (
        ctx.rapids_mpf_alloc_device_bytes_observer().handle()
    ),
    "alloc-host-bytes": lambda ctx: ctx.rapids_mpf_alloc_host_bytes_observer().handle(),
    "alloc-pinned_host-bytes": lambda ctx: (
        ctx.rapids_mpf_alloc_pinned_host_bytes_observer().handle()
    ),
    "copy-device-to-host-bytes": lambda ctx: (
        ctx.rapids_mpf_copy_device_to_host_bytes_observer().handle()
    ),
    "copy-host-to-device-bytes": lambda ctx: (
        ctx.rapids_mpf_copy_host_to_device_bytes_observer().handle()
    ),
    "copy-device-to-pinned_host-bytes": lambda ctx: (
        ctx.rapids_mpf_copy_device_to_pinned_host_bytes_observer().handle()
    ),
    "copy-pinned_host-to-device-bytes": lambda ctx: (
        ctx.rapids_mpf_copy_pinned_host_to_device_bytes_observer().handle()
    ),
    "shuffle-payload-send": lambda ctx: (
        ctx.rapids_mpf_shuffle_payload_send_bytes_observer().handle()
    ),
    "shuffle-payload-recv": lambda ctx: (
        ctx.rapids_mpf_shuffle_payload_recv_bytes_observer().handle()
    ),
}


@contextlib.contextmanager
def memory_resource_sampler(
    resources: Mapping[uuid.UUID, Callable[[], int]],
    *,
    interval_s: float,
    quent_session: QuentSession,
    query_id: uuid.UUID,
    worker_id: uuid.UUID,
    statistics: Statistics | None = None,
) -> Iterator[None]:
    """
    Sample memory-resource occupancy and byte counters on one background thread.

    Parameters
    ----------
    resources
        Mapping from each declared sampled-memory-resource ID to a callable
        returning its current allocation in bytes.
    interval_s
        Seconds between readings. Must be positive.
    quent_session
        Quent session to use for declaring the metric stream.
    query_id
        UUID identifier for the query. The lifetime of this context should match
        the lifetime of the query execution.
    worker_id
        UUID identifier for the worker reporting the byte counters.
    statistics
        Worker statistics to sample when enabled, if supplied.

    Notes
    -----
    This function handles the declaration, sampling, and finalization of the
    metric stream.

    - Initial samples and memory stream declarations happen on the calling thread.
    - Periodic samples and newly discovered counter declarations share one thread.
    - After joining that thread, the caller takes a final counter sample and stops
      the streams.

    Raises
    ------
    ValueError
        If ``interval_s`` is not positive.
    Exception
        If the background thread raises an exception.
    """
    stop_event = threading.Event()
    metrics: dict[uuid.UUID, quent_bindings.MemoryResourceOccupancyHandle] = {}
    counters: dict[str, _CounterHandle] = {}
    errors: list[BaseException] = []
    thread: threading.Thread | None = None
    thread_started = False

    def sample_counters() -> None:
        if statistics is None or not statistics.enabled:
            return
        # Copy once under the statistics lock; to_dict() rounds via JSON.
        snapshot = statistics.copy()
        for name in snapshot.list_stat_names():
            factory = _BYTE_COUNTER_OBSERVERS.get(name)
            if factory is None:
                continue
            value = snapshot.get_stat(name)["value"]
            if name not in counters:
                handle = factory(quent_session.binding_context)
                handle.started(query=query_id, worker=worker_id)
                counters[name] = handle
            counters[name].sampled(value=float(value))

    def run() -> None:
        try:
            while not stop_event.wait(interval_s):
                for resource_id, read_allocated in resources.items():
                    metrics[resource_id].sampled(value=read_allocated())
                sample_counters()
        except BaseException as error:
            errors.append(error)
            stop_event.set()

    def stop(*, final_sample: bool = False) -> None:
        stop_event.set()
        if thread_started:
            try:
                assert thread is not None
                thread.join()
            except BaseException as error:
                errors.append(error)
        if final_sample and not errors:
            try:
                sample_counters()
            except BaseException as error:
                errors.append(error)
        handles: tuple[
            quent_bindings.MemoryResourceOccupancyHandle | _CounterHandle,
            ...,
        ] = (
            *metrics.values(),
            *counters.values(),
        )
        for metric_handle in handles:
            try:
                metric_handle.stopped()
            except BaseException as error:
                errors.append(error)

    try:
        # Declare one metric stream per resource on the main thread, recording
        # each one before starting the next. A single background thread
        # samples all of them.
        for resource_id, read_allocated in resources.items():
            allocated = read_allocated()
            metric = quent_session.binding_context.memory_resource_occupancy_observer().handle()
            metric.started(
                query=query_id,
                memory=resource_id,
            )
            metrics[resource_id] = metric
            metric.sampled(value=allocated)

        sample_counters()
        thread = threading.Thread(
            target=run, name="cudf-polars-memory-sampler", daemon=True
        )
        thread.start()
        thread_started = True
    except BaseException as startup_error:
        stop()
        if errors:
            raise BaseExceptionGroup(
                "memory resource sampler startup failed", [startup_error, *errors]
            ) from None
        raise

    try:
        yield
    except BaseException as query_error:
        stop(final_sample=True)
        if errors:
            raise BaseExceptionGroup(
                "query and memory resource sampler failed", [query_error, *errors]
            ) from None
        raise
    else:
        stop(final_sample=True)
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise BaseExceptionGroup("memory resource sampler failed", errors)
