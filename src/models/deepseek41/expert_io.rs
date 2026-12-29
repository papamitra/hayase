//! Static routing and opt-in accounting start after the last preload.
use super::{DeepSeek41, EXPERTS, LAYERS, TOP_EXPERTS, dspark, invalid};
use crate::gguf::RowAudit;
use serde_json::json;
use std::{io, sync::Arc};

pub(super) fn is_expert_weight(name: &str) -> bool {
    name.ends_with("_exps.weight") || name.ends_with("_shexp.weight")
}

pub(super) struct ExpertIo {
    target: Arc<RowAudit>,
    draft: Option<Arc<RowAudit>>,
    engram: Arc<RowAudit>,
    embedding: Arc<RowAudit>,
    pub(super) routes: u64,
    pub(super) nonresident: u64,
}

impl ExpertIo {
    // A cancelled request may have ended before report() drained its counts.
    pub(super) fn reset(&mut self) {
        self.routes = 0;
        self.nonresident = 0;
        self.target.take_bytes();
        if let Some(draft) = &self.draft {
            draft.take_bytes();
        }
        self.engram.take_bytes();
        self.embedding.take_bytes();
    }

    pub(super) fn report(&mut self, phase: &str, wait: Option<u64>, storage: Option<u64>) {
        eprintln!(
            "{}",
            json!({
                "event": "expert_io", "phase": phase,
                "target_bytes": self.target.take_bytes(),
                "draft_bytes": self.draft.as_ref().map_or(0, |m| m.take_bytes()),
                "engram_bytes": self.engram.take_bytes(),
                "embedding_bytes": self.embedding.take_bytes(),
                "target_wait_ns": wait,
                "process_storage_read_bytes": storage,
                "routes": std::mem::take(&mut self.routes),
                "nonresident": std::mem::take(&mut self.nonresident),
            })
        );
    }
}

impl DeepSeek41<'_> {
    pub(super) fn monitor_expert_io(
        &mut self,
        mut drafter: Option<&mut dspark::Drafter<'_>>,
        sealed: bool,
        stats: bool,
    ) -> io::Result<()> {
        let loaded = self.gpu.preloaded_experts();
        // The cache allocator may halve its budget and retry. Never turn
        // that fallback into silently dropping most of the router choices.
        if sealed {
            if loaded < LAYERS * EXPERTS * 4 / 5 {
                return Err(invalid(format!(
                    "resident-only needs at least 80% of routed experts; loaded {loaded}"
                )));
            }
            self.gpu.pin_preloaded_experts(TOP_EXPERTS)?;
            self.resident_experts_only = true;
            // Once expert streaming stops, the remaining target reads are
            // scattered embedding rows. Keep sequential readahead for startup.
            #[cfg(feature = "cuda")]
            self.model.advise_random_reads();
        }
        let target = self.model.audit_rows(is_expert_weight, sealed)?;
        let draft = drafter
            .as_mut()
            .map(|d| d.audit_experts(sealed))
            .transpose()?;
        if stats {
            let engram = self
                .model
                .audit_rows(|n| n == "per_layer_token_embd.weight", false)?;
            let embedding = self.model.audit_rows(|n| n == "token_embd.weight", false)?;
            self.expert_io = Some(ExpertIo {
                target,
                draft,
                engram,
                embedding,
                routes: 0,
                nonresident: 0,
            });
            eprintln!(
                "{}",
                json!({
                    "event": "expert_residency", "target": loaded,
                    "draft": drafter.as_ref().map_or(0, |d| d.preloaded_experts()),
                    "routed_bytes": self.gpu.routed_cache_bytes(),
                    "dense_bytes": self.gpu.resident_weight_bytes(),
                    "attention_bytes": self.gpu.attention_cache_bytes(),
                    "prefill_bytes": self.gpu.prefill_bytes(),
                    "staging_bytes": self.gpu.staging_buffer_bytes(),
                    "pinned_bytes": self.gpu.pinned_weight_staging_bytes(),
                    "residual_bytes": self.gpu.residual_bytes(),
                    "sealed": sealed,
                })
            );
        }
        Ok(())
    }
}
