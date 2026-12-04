# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import uuid
from unittest.mock import MagicMock

from rapidsmpf.memory.buffer import MemoryType
from rapidsmpf.memory.buffer_resource import (
    MemoryEventBatch,
    SpillEvent,
    SpillReason,
)
from rapidsmpf.memory.reservation_events import ReservationContext

from cudf_polars.quent._reservation_deltas import ReservationDeltaIngestor
from cudf_polars.quent._reservation_sites import ReservationSite
from cudf_polars.quent._spill_events import SpillEventIngestor

WORKER = uuid.UUID(int=1)
DEVICE_TO_HOST = uuid.UUID(int=3)


def _spill(
    *,
    trigger: ReservationContext,
    owner: ReservationContext,
    reason: SpillReason = SpillReason.DEVICE_RESERVATION,
    source_type: MemoryType = MemoryType.DEVICE,
) -> SpillEvent:
    return SpillEvent(
        start_ns=100,
        end_ns=150,
        reason=reason,
        trigger=trigger,
        owner=owner,
        source_type=source_type,
        destination_type=MemoryType.HOST,
        bytes=64,
    )


def _ingestors() -> tuple[ReservationDeltaIngestor, SpillEventIngestor, MagicMock]:
    context = MagicMock()
    reservations = ReservationDeltaIngestor(
        MagicMock(), WORKER, {"device": uuid.UUID(int=2)}
    )
    spills = SpillEventIngestor(
        context, WORKER, {("device", "host"): DEVICE_TO_HOST}, reservations.resolve
    )
    return reservations, spills, context


def test_emits_attributed_spill_with_event_timestamps() -> None:
    reservations, spills, context = _ingestors()
    trigger_actor, owner_actor = uuid.uuid4(), uuid.uuid4()
    trigger = reservations.token(trigger_actor, ReservationSite.EVALUATE_CHUNK)
    owner = reservations.token(owner_actor, ReservationSite.CHANNEL_SEND)

    spills.ingest(
        MemoryEventBatch(
            reservation_events=[],
            spill_events=[_spill(trigger=trigger, owner=owner)],
            dropped_spill_event_count=2,
        )
    )

    transferring = context.spill_observer.return_value.handle.return_value
    transferring.transferring_at.assert_called_once_with(
        100,
        worker=WORKER,
        reason="device_reservation",
        trigger=trigger_actor,
        owner=owner_actor,
        trigger_site="evaluate.chunk",
        owner_site="channel.send",
        channel={"target": DEVICE_TO_HOST, "data": {"bytes": 64}},
    )
    transferring.transferring_at.return_value.completed_at.assert_called_once_with(150)
    assert spills.dropped_event_count == 2


def test_owner_resolves_after_actor_retires() -> None:
    reservations, spills, context = _ingestors()
    owner_actor = uuid.uuid4()
    owner = reservations.token(owner_actor, ReservationSite.CHUNK_STORE_INSERT)
    reservations.retire((owner,), 90)

    spills.ingest(
        MemoryEventBatch(
            reservation_events=[],
            spill_events=[
                _spill(
                    trigger=ReservationContext(),
                    owner=owner,
                    reason=SpillReason.PERIODIC,
                )
            ],
        )
    )

    kwargs = context.spill_observer.return_value.handle.return_value.transferring_at.call_args.kwargs
    assert kwargs["reason"] == "periodic"
    assert kwargs["trigger"] is None
    assert kwargs["trigger_site"] is None
    assert kwargs["owner"] == owner_actor
    assert kwargs["owner_site"] == "chunk.store.insert"


def test_skips_spill_without_channel() -> None:
    _, spills, context = _ingestors()

    spills.ingest(
        MemoryEventBatch(
            reservation_events=[],
            spill_events=[
                _spill(
                    trigger=ReservationContext(),
                    owner=ReservationContext(),
                    source_type=MemoryType.PINNED_HOST,
                )
            ],
        )
    )

    context.spill_observer.assert_not_called()
