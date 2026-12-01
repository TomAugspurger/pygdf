// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use cudf_polars_quent_store::{CudfPolars, CudfPolarsEvent, SCHEMA_DIGEST};
use quent_browser_bundle::Capabilities;
use quent_browser_bundle_build::{BuildOptions, GenerationSummary};
use quent_events::{Event, EventPayload};
use quent_nvtx_events::NvtxEvent;
use quent_store::{context::ContextSet, event::filesystem};

use crate::{BrowserPayloadV1Ref, MODEL_NAME, NvtxContextEvents, PAYLOAD_CODEC_V1, engine_id};

/// Convert a completed collector directory or Quent ZIP to a browser bundle.
pub fn generate_bundle(
    input: &Path,
    output: &Path,
) -> Result<GenerationSummary, quent_browser_bundle_build::Error> {
    quent_browser_bundle_build::generate_bundle_with_payload::<CudfPolars>(
        input,
        output,
        &BuildOptions {
            model_name: MODEL_NAME,
            schema_digest: SCHEMA_DIGEST,
            analyzer_revision: option_env!("QUENT_SOURCE_COMMIT")
                .unwrap_or(env!("CARGO_PKG_VERSION")),
            capabilities: Capabilities {
                data_flow: false,
                nvtx: true,
            },
        },
        engine_id,
        |root, context_ids, events: &[Event<CudfPolarsEvent>]| {
            let mut nvtx_contexts = Vec::new();
            for &context_id in context_ids {
                if !root
                    .join(context_id.to_string())
                    .join(NvtxEvent::NAME)
                    .is_dir()
                {
                    continue;
                }
                let events =
                    filesystem::Loader::<CudfPolars>::new(root, ContextSet::one(context_id))
                        .payload_events::<NvtxEvent>()?
                        .collect::<Result<Vec<_>, quent_store::Error>>()?;
                nvtx_contexts.push(NvtxContextEvents { context_id, events });
            }
            let payload = postcard::to_allocvec(&BrowserPayloadV1Ref {
                events,
                nvtx_contexts: &nvtx_contexts,
            })?;
            Ok((PAYLOAD_CODEC_V1.to_owned(), payload))
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use cudf_polars_quent_store::{EngineEvent, Implementation};
    use quent_events::Event;
    use quent_nvtx_events::NvtxEvent;
    use uuid::Uuid;

    const MODEL_INFO: &str = r#"{"model":{"name":"CudfPolars","package":"test","source":{"version":"test"},"analyzer_package":"cudf-polars-quent-analyzer"},"quent":{"version":"test"}}"#;

    #[test]
    fn converts_a_multi_event_context() {
        let temp = tempfile::tempdir().unwrap();
        let context_id = Uuid::now_v7();
        let engine_id = Uuid::now_v7();
        let context = temp.path().join(context_id.to_string());
        let engine_dir = context.join("Engine");
        std::fs::create_dir_all(&engine_dir).unwrap();
        let events = [
            Event::new(
                engine_id,
                1,
                EngineEvent::Init {
                    seq: 0,
                    instance_name: "test".into(),
                    implementation: Implementation {
                        name: "cudf-polars".into(),
                        version: "test".into(),
                        backend: "spmd".into(),
                        custom_attributes: Default::default(),
                    },
                },
            ),
            Event::new(engine_id, 2, EngineEvent::Exit { seq: 1 }),
        ];
        let ndjson = events
            .iter()
            .map(|event| serde_json::to_string(event).unwrap())
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(engine_dir.join(format!("{engine_id}.ndjson")), ndjson).unwrap();
        let nvtx_dir = context.join(NvtxEvent::NAME);
        std::fs::create_dir_all(&nvtx_dir).unwrap();
        let nvtx_event = Event::new(
            Uuid::now_v7(),
            2,
            NvtxEvent::DomainCreate {
                domain: 1,
                name: "libcudf".into(),
            },
        );
        std::fs::write(
            nvtx_dir.join("events.ndjson"),
            serde_json::to_string(&nvtx_event).unwrap(),
        )
        .unwrap();
        std::fs::write(context.join("model.qmi"), MODEL_INFO).unwrap();
        let output = temp.path().join("trace.quent-browser");

        let summary = generate_bundle(temp.path(), &output).unwrap();
        let bytes = std::fs::read(&output).unwrap();
        let service =
            crate::load_browser_service(&bytes).expect("analyzer accepts the generated bundle");
        assert!(
            service
                .nvtx_catalog_json(&context_id.to_string(), "0")
                .unwrap()
                .contains("libcudf")
        );
        let decoded = quent_browser_bundle::decode(&bytes).unwrap();
        let decoded_events: crate::BrowserPayloadV1 =
            postcard::from_bytes(decoded.payload).unwrap();

        assert_eq!(summary.engine_id, engine_id);
        assert_eq!(summary.context_count, 1);
        assert_eq!(summary.event_count, 2);
        assert_eq!(decoded_events.events.len(), 2);
        assert_eq!(decoded_events.nvtx_contexts.len(), 1);
        assert_eq!(decoded.metadata.codec, crate::PAYLOAD_CODEC_V1);
        assert!(decoded.metadata.capabilities.nvtx);
        assert_eq!(
            decoded.metadata.analyzer_revision,
            option_env!("QUENT_SOURCE_COMMIT").unwrap_or(env!("CARGO_PKG_VERSION"))
        );
        let quent = quent_events::build_info::quent();
        assert_eq!(
            decoded.metadata.quent_revision,
            quent.commit.unwrap_or(quent.version)
        );
        assert_eq!(
            decoded.metadata.model_provenance.unwrap()["model"]["name"],
            "CudfPolars"
        );
    }

    #[test]
    fn rejects_context_without_an_engine() {
        let temp = tempfile::tempdir().unwrap();
        let context = temp.path().join(Uuid::now_v7().to_string());
        std::fs::create_dir_all(&context).unwrap();
        std::fs::write(context.join("model.qmi"), MODEL_INFO).unwrap();

        let error =
            generate_bundle(temp.path(), &temp.path().join("trace.quent-browser")).unwrap_err();
        assert!(error.to_string().contains("exactly one engine"));
    }
}
