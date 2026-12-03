// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use quent_dynamic_attributes::{DynamicAttribute, DynamicStruct};
use quent_time::TimeUnixNanoSec;
use uuid::Uuid;

use crate::generated::RapidsMpfByteCounterEvent;

#[derive(Default)]
pub(super) struct ByteCounterBuilder {
    started: Option<(Uuid, Uuid, String)>,
    latest: Option<(TimeUnixNanoSec, f64)>,
    stopped_at: Option<TimeUnixNanoSec>,
}

impl ByteCounterBuilder {
    pub(super) fn push(&mut self, timestamp: TimeUnixNanoSec, event: &RapidsMpfByteCounterEvent) {
        match event {
            RapidsMpfByteCounterEvent::Started {
                query,
                worker,
                stat_name,
            } => self.started = Some((query.target, worker.target, stat_name.clone())),
            RapidsMpfByteCounterEvent::Sampled { value } => {
                // The bundle needs only the latest reading, not a sum or an
                // occupancy span. Imports need not arrive in timestamp order.
                if value.is_finite() && self.latest.is_none_or(|(latest, _)| timestamp >= latest) {
                    self.latest = Some((timestamp, *value));
                }
            }
            RapidsMpfByteCounterEvent::Stopped => self.stopped_at = Some(timestamp),
        }
    }

    pub(super) fn finish(self, id: Uuid) -> Option<(Uuid, ByteCounterReading)> {
        let (query_id, worker_id, stat_name) = self.started?;
        let (timestamp, value) = self.latest?;
        Some((
            query_id,
            ByteCounterReading {
                id,
                worker_id,
                stat_name,
                timestamp,
                value,
                complete: self.stopped_at.is_some_and(|stopped| stopped >= timestamp),
            },
        ))
    }
}

pub(super) struct ByteCounterReading {
    pub(super) id: Uuid,
    pub(super) worker_id: Uuid,
    pub(super) stat_name: String,
    timestamp: TimeUnixNanoSec,
    value: f64,
    complete: bool,
}

impl ByteCounterReading {
    pub(super) fn to_ui(&self) -> DynamicStruct {
        DynamicStruct(vec![
            DynamicAttribute::string("stream_id", self.id.to_string()),
            DynamicAttribute::string("worker_id", self.worker_id.to_string()),
            DynamicAttribute::string("stat_name", &self.stat_name),
            DynamicAttribute::f64("value", self.value),
            DynamicAttribute::u64("sample_time_unix_ns", self.timestamp),
            DynamicAttribute::u8("complete", u8::from(self.complete)),
        ])
    }
}
