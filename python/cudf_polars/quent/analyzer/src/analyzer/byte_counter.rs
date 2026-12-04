// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use quent_dynamic_attributes::{DynamicAttribute, DynamicStruct};
use quent_time::{TimeUnixNanoSec, bin::BinnedSpan};
use uuid::Uuid;

use crate::generated::*;

pub(super) const COUNTER_TYPE_PREFIX: &str = "rapidsmpf_";
pub(super) const COUNTER_CAPACITY: &str = "cumulative_bytes";

pub(super) enum ByteCounterEvent {
    Started {
        query: Uuid,
        worker: Uuid,
        name: &'static str,
    },
    Sampled(f64),
    Stopped,
}

pub(super) fn byte_counter_event(event: &CudfPolarsEvent) -> Option<ByteCounterEvent> {
    macro_rules! decode {
        ($($variant:ident, $payload:ident, $name:literal);+ $(;)?) => {
            match event {
                $(CudfPolarsEvent::$variant(event) => match event {
                    $payload::Started { query, worker } =>
                        Some(ByteCounterEvent::Started { query: query.target, worker: worker.target, name: $name }),
                    $payload::Sampled { value } => Some(ByteCounterEvent::Sampled(*value)),
                    $payload::Stopped => Some(ByteCounterEvent::Stopped),
                },)+
                _ => None,
            }
        };
    }
    decode!(
        RapidsMpfAllocDeviceBytes, RapidsMpfAllocDeviceBytesEvent, "alloc-device-bytes";
        RapidsMpfAllocHostBytes, RapidsMpfAllocHostBytesEvent, "alloc-host-bytes";
        RapidsMpfAllocPinnedHostBytes, RapidsMpfAllocPinnedHostBytesEvent, "alloc-pinned_host-bytes";
        RapidsMpfCopyDeviceToHostBytes, RapidsMpfCopyDeviceToHostBytesEvent, "copy-device-to-host-bytes";
        RapidsMpfCopyHostToDeviceBytes, RapidsMpfCopyHostToDeviceBytesEvent, "copy-host-to-device-bytes";
        RapidsMpfCopyDeviceToPinnedHostBytes, RapidsMpfCopyDeviceToPinnedHostBytesEvent, "copy-device-to-pinned_host-bytes";
        RapidsMpfCopyPinnedHostToDeviceBytes, RapidsMpfCopyPinnedHostToDeviceBytesEvent, "copy-pinned_host-to-device-bytes";
        RapidsMpfShufflePayloadSendBytes, RapidsMpfShufflePayloadSendBytesEvent, "shuffle-payload-send";
        RapidsMpfShufflePayloadRecvBytes, RapidsMpfShufflePayloadRecvBytesEvent, "shuffle-payload-recv";
    )
}

#[derive(Default)]
pub(super) struct ByteCounterBuilder {
    started: Option<(Uuid, Uuid, &'static str)>,
    samples: Vec<(TimeUnixNanoSec, f64)>,
    stopped_at: Option<TimeUnixNanoSec>,
}

impl ByteCounterBuilder {
    pub(super) fn push(&mut self, timestamp: TimeUnixNanoSec, event: ByteCounterEvent) {
        match event {
            ByteCounterEvent::Started {
                query,
                worker,
                name,
            } => {
                self.started = Some((query, worker, name));
            }
            ByteCounterEvent::Sampled(value) => {
                if value.is_finite() {
                    self.samples.push((timestamp, value));
                }
            }
            ByteCounterEvent::Stopped => self.stopped_at = Some(timestamp),
        }
    }

    pub(super) fn finish(mut self, id: Uuid) -> Option<(Uuid, ByteCounterReading)> {
        let (query_id, worker_id, stat_name) = self.started?;
        self.samples.sort_by_key(|(timestamp, _)| *timestamp);
        let &(timestamp, _) = self.samples.last()?;
        Some((
            query_id,
            ByteCounterReading {
                id,
                worker_id,
                stat_name,
                samples: self.samples,
                complete: self.stopped_at.is_some_and(|stopped| stopped >= timestamp),
            },
        ))
    }
}

pub(super) struct ByteCounterReading {
    pub(super) id: Uuid,
    pub(super) worker_id: Uuid,
    pub(super) stat_name: &'static str,
    pub(super) samples: Vec<(TimeUnixNanoSec, f64)>,
    complete: bool,
}

impl ByteCounterReading {
    pub(super) fn resource_type(&self) -> String {
        format!("{COUNTER_TYPE_PREFIX}{}", self.stat_name)
    }

    pub(super) fn to_ui(&self) -> DynamicStruct {
        let (timestamp, value) = *self.samples.last().expect("counter contains samples");
        DynamicStruct(vec![
            DynamicAttribute::string("stream_id", self.id.to_string()),
            DynamicAttribute::string("worker_id", self.worker_id.to_string()),
            DynamicAttribute::string("stat_name", self.stat_name),
            DynamicAttribute::f64("value", value),
            DynamicAttribute::u64("sample_time_unix_ns", timestamp),
            DynamicAttribute::u8("complete", u8::from(self.complete)),
        ])
    }
}

/// Last observed total in each bin. A rollup combines only streams of the
/// same statistic, and starts when at least one stream has a reading.
pub(super) fn bin_counters<'a>(
    config: BinnedSpan,
    counters: impl Iterator<Item = &'a ByteCounterReading>,
) -> Vec<Option<f64>> {
    let mut values = vec![None; config.num_bins().get() as usize];
    for counter in counters {
        let mut samples = counter.samples.iter().peekable();
        let mut latest = None;
        for (index, value) in values.iter_mut().enumerate() {
            let bin = config.bin(index as u64).expect("index is in range");
            while samples.peek().is_some_and(|(timestamp, _)| {
                *timestamp < bin.end()
                    || (*timestamp == bin.end() && bin.end() == config.span.end())
            }) {
                latest = samples.next().map(|(_, value)| *value);
            }
            if let Some(latest) = latest {
                *value = Some(value.unwrap_or(0.0) + latest);
            }
        }
    }
    values
}
