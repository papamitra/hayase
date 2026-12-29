//! Static routing and opt-in accounting start after the last preload.
use super::{DeepSeek41, EXPERTS, LAYERS, TOP_EXPERTS, dspark, invalid};
use crate::gguf::RowAudit;
use crate::packed_gpu::ExpertStorage;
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
    pub(super) coverage: Coverage,
}

// Count router choices before any optional pruning. A compact route
// contributes part of its original computation and is not a cache miss.
#[derive(Default)]
pub(super) struct Coverage {
    rows: u64,
    routes: u64,
    nonresident: u64,
    fully_missing: u64,
    first_missing: u64,
    weight: f64,
    missing_weight: f64,
    compact: u64,
    first_compact: u64,
    compact_weight: f64,
}

impl Coverage {
    pub(super) fn observe(
        &mut self,
        routes: &[(usize, f32)],
        storage: impl Fn(usize) -> ExpertStorage,
    ) {
        let before = self.nonresident;
        self.rows += 1;
        self.routes += routes.len() as u64;
        for (rank, &(id, weight)) in routes.iter().enumerate() {
            self.weight += f64::from(weight);
            match storage(id) {
                ExpertStorage::Missing => {
                    self.nonresident += 1;
                    self.first_missing += u64::from(rank == 0);
                    self.missing_weight += f64::from(weight);
                }
                ExpertStorage::Compact => {
                    self.compact += 1;
                    self.first_compact += u64::from(rank == 0);
                    self.compact_weight += f64::from(weight);
                }
                ExpertStorage::Full => {}
            }
        }
        self.fully_missing +=
            u64::from(!routes.is_empty() && self.nonresident - before == routes.len() as u64);
    }
}

impl ExpertIo {
    // A cancelled request may have ended before report() drained its counts.
    pub(super) fn reset(&mut self) {
        self.coverage = Coverage::default();
        self.target.take_bytes();
        if let Some(draft) = &self.draft {
            draft.take_bytes();
        }
        self.engram.take_bytes();
        self.embedding.take_bytes();
    }

    pub(super) fn report(&mut self, phase: &str, wait: Option<u64>, storage: Option<u64>) {
        let c = std::mem::take(&mut self.coverage);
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
                "routes": c.routes, "nonresident": c.nonresident,
                "routed_rows": c.rows, "all_nonresident_rows": c.fully_missing,
                "first_nonresident_rows": c.first_missing,
                "compact_routes": c.compact, "first_compact_rows": c.first_compact,
                "compact_weight": c.compact_weight,
                "route_weight": c.weight, "nonresident_weight": c.missing_weight,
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
                coverage: Coverage::default(),
            });
            eprintln!(
                "{}",
                json!({
                    "event": "expert_residency", "target": loaded,
                    "experts_kept_one_eighth": self.gpu.partial_expert_counts()[0],
                    "experts_kept_one_quarter": self.gpu.partial_expert_counts()[1],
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinguishes_first_choice_from_weight_and_all_missing() {
        let mut c = Coverage::default();
        use ExpertStorage::*;
        c.observe(&[(1, 0.25), (4, 0.75)], |id| {
            if id == 4 { Compact } else { Missing }
        });
        c.observe(&[(2, 0.5), (3, 0.5)], |_| Missing);
        c.observe(&[(0, 1.)], |_| Full);
        assert_eq!((c.rows, c.routes, c.nonresident), (3, 5, 3));
        assert_eq!((c.first_missing, c.fully_missing), (2, 1));
        assert_eq!((c.weight, c.missing_weight), (3., 1.25));
        c.observe(&[(0, 1.)], |_| Compact);
        assert_eq!((c.compact, c.first_compact, c.compact_weight), (2, 1, 1.75));
        assert_eq!((c.nonresident, c.fully_missing), (3, 1));
    }

    #[test]
    fn guards_both_expert_types_but_allows_router_and_embeddings() {
        for suffix in ["exps", "shexp"] {
            for projection in ["gate", "up", "down"] {
                assert!(is_expert_weight(&format!(
                    "blk.0.ffn_{projection}_{suffix}.weight"
                )));
            }
        }
        for name in [
            "blk.1.ffn_gate_inp.weight",
            "per_layer_token_embd.weight",
            "token_embd.weight",
        ] {
            assert!(!is_expert_weight(name));
        }
    }
}
