use super::*;

#[repr(C)]
pub(super) struct Mtp {
    linear: Ptr,
    norm_e: Ptr,
    norm_h: Ptr,
    norm: Ptr,
    pub(super) mixer: Mixer,
    feed: Feed,
    pub(super) cache: Ptr,
    pub(super) last: Ptr,
    draft: Ptr,
    pub(super) list: Ptr,
}
unsafe extern "C" {
    fn nc_keep_second(kv: Ptr, keys: Ptr, dest: u32) -> i32;
    fn nc_draft_rows() -> u32;
    pub(super) fn nc_mtp_prompt32(
        m: &Mtp,
        embed: Ptr,
        ids: Ptr,
        s: Ptr,
        pos: u32,
        read: Ptr,
        norm: Ptr,
        streams: Ptr,
        images: Ptr,
    ) -> i32;
    fn nc_mtp_prime(m: &Mtp, embed: Ptr, id: Ptr, s: Ptr, pos: u32, images: Ptr) -> i32;
    fn nc_mtp_remember(m: &Mtp, read: Ptr, norm: Ptr, streams: Ptr) -> i32;
    fn nc_mtp_draft(
        m: &Mtp,
        embed: Ptr,
        head: Ptr,
        head_q8: u32,
        ids: Ptr,
        s: Ptr,
        pos: u32,
        depth: u32,
        gap: f32,
        lookup_cap: u32,
        used: *mut u32,
    ) -> i32;
    fn nc_verify_head(
        read: Ptr,
        norm: Ptr,
        head: Ptr,
        head_q8: u32,
        screen: Ptr,
        s: Ptr,
        streams: Ptr,
        ids: Ptr,
        width: u32,
    ) -> i32;
    fn nc_restore_gdp(h: Ptr, accepted: u32) -> i32;
}
impl Loader {
    pub(super) fn bind_mtp(&mut self) -> Result<Option<Mtp>> {
        if self.depth == 0 {
            return Ok(None);
        }
        if self.depth > 2 {
            return Err("NC MTP depth must be 0, 1 or 2".into());
        }
        Ok(Some(Mtp {
            linear: self.packed("mtp_linear.weight", &[3072, 6144])?,
            norm_e: self.bf("mtp_norm_e.weight", &[3072])?,
            norm_h: self.bf("mtp_norm_h.weight", &[3072])?,
            norm: self.bf("mtp_norm.weight", &[3072])?,
            mixer: self.mixer("mtp_layers.0", false)?,
            feed: self.feed("mtp_layers.0", true)?,
            cache: self.alloc(self.context * 512 * 4)?,
            last: self.alloc(3072 * 4)?,
            draft: self.alloc(3072 * 4)?,
            list: self.alloc(4 * (2048 + unsafe { nc_draft_rows() } as usize))?,
        }))
    }
}
fn stop(id: u32) -> bool {
    id < 1000 && !matches!(id, 34 | 35)
}
pub(super) const MAX_LOOKUP: usize = 12;
// nc_decode.cuh reserves a bonus prediction and a draft length before the IDs.
const WIDE_START: usize = MAX_LOOKUP + 2;
const VERIFY_WORDS: usize = WIDE_START + MAX_LOOKUP;

pub(super) fn lookup_limit(
    depth: usize,
    setting: std::result::Result<&str, &std::env::VarError>,
) -> usize {
    match (depth, setting) {
        (2, Ok("12")) => MAX_LOOKUP,
        (2, Ok("1" | "2")) => 2,
        #[cfg(not(feature = "nc-hip-server"))]
        (2, Err(std::env::VarError::NotPresent)) => MAX_LOOKUP,
        _ => 0,
    }
}

// Keep sampling on the original pair layout. Always reserve the bonus token.
fn lookup_cap(widen: bool, sampling: bool, remaining: usize) -> usize {
    remaining.min(if widen && !sampling { MAX_LOOKUP } else { 2 })
}

fn prefix(proposed: &[u32], actual: &[u32]) -> usize {
    proposed
        .iter()
        .zip(actual)
        .take_while(|(a, b)| a == b && !stop(**a))
        .count()
}
impl Session {
    // MTP slot t pairs the target hidden state at t with the embedding at t+1.
    pub(super) fn prime(&self, j: usize) -> Result<()> {
        self.prime_from(j, j)
    }
    fn prime_from(&self, j: usize, id: usize) -> Result<()> {
        if let Some(m) = &self.model.mtp {
            let pos = self.pos + j as u32;
            if pos > 0 {
                ok(unsafe {
                    nc_mtp_prime(
                        m,
                        self.model.embedding,
                        self.token.0.byte_add(id * 4),
                        self.scratch.0,
                        pos - 1,
                        self.model.images,
                    )
                })?;
            }
        }
        Ok(())
    }
    pub(super) fn remember(&self, j: usize) -> Result<()> {
        if let Some(m) = &self.model.mtp {
            ok(unsafe {
                nc_mtp_remember(
                    m,
                    self.model.read,
                    self.model.norm,
                    self.streams.0.byte_add(j * 9216 * 4),
                )
            })?;
        }
        Ok(())
    }
    fn verify_head(&self, width: usize) -> Result<()> {
        ok(unsafe {
            nc_verify_head(
                self.model.read,
                self.model.norm,
                self.model.head,
                self.model.head_q8,
                self.model.screen,
                self.scratch.0,
                self.streams.0,
                self.token.0,
                width as u32,
            )
        })
    }
    // KV tails are overwritten at the next step. GDP state needs a real checkpoint.
    #[cfg(test)]
    pub(super) fn rollback(&mut self, depth: usize, accepted: usize) -> Result<()> {
        if accepted < depth {
            self.restore(accepted)?;
            self.pos -= (depth - accepted) as u32;
            self.remember(accepted)?;
        }
        Ok(())
    }
    fn restore(&self, accepted: usize) -> Result<()> {
        for stage in &self.model.stages {
            if stage.mixer.as_ref().is_some_and(|m| !m.cq.is_null()) {
                ok(unsafe { nc_restore_gdp(stage.state, accepted as u32) })?;
            }
        }
        Ok(())
    }
    #[cfg(test)]
    fn count_batch(&mut self, depth: usize, fork: bool) {
        self.branches += usize::from(fork);
        self.decode_calls += 1;
        let rows = decode_rows(self.pos as usize, depth, fork);
        self.attention_rows[0] += rows[0];
        self.attention_rows[1] += rows[1];
    }
    // Keep the original eight-word transfer unless wide proposals are enabled.
    fn verification_ids(&self) -> Result<[u32; VERIFY_WORDS]> {
        let mut ids = [0u32; VERIFY_WORDS];
        ok(unsafe {
            super::super::cudaMemcpy(
                ids.as_mut_ptr().cast(),
                self.token.0,
                if self.model.lookup > 2 {
                    size_of_val(&ids)
                } else {
                    8 * size_of::<u32>()
                },
                2,
            )
        })?;
        Ok(ids)
    }
    pub(super) fn generate(
        &mut self,
        limit: usize,
        emit: impl FnMut(u32) -> Result<()>,
    ) -> Result<usize> {
        self.generate_chat(limit, false, None, emit)
    }
    pub(super) fn generate_chat(
        &mut self,
        limit: usize,
        tools: bool,
        mut sample: Option<&mut dyn FnMut(&Session, usize, usize) -> Result<()>>,
        mut emit: impl FnMut(u32) -> Result<()>,
    ) -> Result<usize> {
        let mut n = 0;
        // A one-logit gap controls only proposal layout. Verification always
        // uses the full target vocabulary and the requested sampling policy.
        const SIBLING_GAP: f32 = 1.0;
        if let Some(draw) = sample.as_mut() {
            draw(self, 0, 0)?;
        }
        let mut actual = self.verification_ids()?;
        let mut accepted = 0;
        let mut widen = false;
        loop {
            for &id in &actual[..=accepted] {
                if stop(id) && !(tools && matches!(id, 9 | 32)) {
                    return Ok(n);
                }
                emit(id)?;
                n += 1;
            }
            if n == limit {
                return Ok(n);
            }
            let remaining =
                (limit - n - 1).min(self.model.context.saturating_sub(self.pos as usize + 1));
            let mut depth = self.model.depth.min(remaining);
            if depth == 0 {
                #[cfg(test)]
                self.count_batch(depth, false);
                self.step(None, true)?;
                if let Some(draw) = sample.as_mut() {
                    draw(self, 0, n)?;
                }
                actual = self.verification_ids()?;
                accepted = 0;
                continue;
            }
            let cap = lookup_cap(widen, sample.is_some(), remaining).min(self.model.lookup);
            let mut used = 0u32;
            let m = self.model.mtp.as_ref().ok_or("missing MTP weights")?;
            ok(unsafe {
                nc_mtp_draft(
                    m,
                    self.model.embedding,
                    self.model.head,
                    self.model.head_q8,
                    self.token.0,
                    self.scratch.0,
                    self.pos - 1,
                    depth as u32,
                    SIBLING_GAP,
                    cap as u32,
                    &mut used,
                )
            })?;
            if used > 0 {
                depth = used as usize;
            }
            self.run_batch(depth + 1, true, &|| false)?;
            self.verify_head(depth + 1)?;
            #[cfg(test)]
            {
                self.verified_batches += 1;
            }
            if let Some(draw) = sample.as_mut() {
                draw(self, 0, n)?;
            }
            actual = self.verification_ids()?;
            let fork = depth == 2 && actual[7] == 1;
            // Sample only reachable target rows. Siblings are alternatives at
            // one position, so both use the same next RNG counter. Rejected
            // guesses must not consume randomness or update penalty counts.
            if let Some(draw) = sample.as_mut() {
                for offset in 1..=depth {
                    let last = actual[offset - 1];
                    if stop(last) {
                        break;
                    }
                    let row = if fork && last == actual[5] {
                        2
                    } else if last == actual[3 + offset] {
                        offset
                    } else {
                        break;
                    };
                    draw(self, row, n + offset)?;
                    actual = self.verification_ids()?;
                    if fork {
                        break;
                    }
                }
            }
            // Wider verification writes predictions through slot 12. Its saved
            // proposals start at slot 14, outside the MTP/sibling layout.
            let start = if depth > 2 { WIDE_START } else { 4 };
            accepted = prefix(
                &actual[start..start + if fork { 1 } else { depth }],
                &actual,
            );
            if used > 0 {
                widen = accepted == depth;
            }
            let second = fork && actual[0] == actual[5] && !stop(actual[0]);
            self.pos -= (depth + 1) as u32;
            #[cfg(test)]
            self.count_batch(depth, fork);
            // The sibling is already live in GDP. Move its KV into the
            // committed position and use its prediction as the bonus token.
            if second {
                for stage in &self.model.stages {
                    if let Some(mix) = stage.mixer.as_ref().filter(|m| m.cq.is_null()) {
                        ok(unsafe { nc_keep_second(stage.state, mix.keys, self.pos + 1) })?;
                    }
                }
                accepted = 1;
                actual[1] = actual[2];
            } else if accepted < depth {
                self.restore(accepted)?;
            }
            // Draft step zero already populated the preceding MTP cache slot.
            // Verification replaced proposal IDs with target predictions.
            self.remember(0)?;
            for j in 1..=accepted {
                self.prime_from(j, j - 1)?;
                self.remember(if second { 2 } else { j })?;
            }
            self.pos += (accepted + 1) as u32;
            self.proposed += depth;
            self.accepted += accepted;
            if accepted > 0 {
                self.token.put(0, &actual[accepted].to_le_bytes())?;
            }
        }
    }
}
#[test]
fn nc_lookup_limits() {
    let absent = Err(&std::env::VarError::NotPresent);
    assert_eq!(
        lookup_limit(2, absent),
        if cfg!(feature = "nc-hip-server") {
            0
        } else {
            12
        }
    );
    assert_eq!(lookup_limit(1, absent), 0);
    assert_eq!(lookup_limit(2, Ok("0")), 0);
    assert_eq!(lookup_limit(2, Ok("1")), 2);
    assert_eq!(lookup_limit(2, Ok("2")), 2);
    assert_eq!(lookup_limit(2, Ok("12")), 12);
    assert_eq!(lookup_limit(0, Ok("12")), 0);
    assert_eq!(lookup_cap(false, false, 20), 2);
    assert_eq!(lookup_cap(true, false, 20), 12);
    assert_eq!(lookup_cap(true, true, 20), 2);
    for n in 0..12 {
        assert_eq!(lookup_cap(true, false, n), n);
    }
}
#[test]
fn nc_prefix() {
    assert_eq!(prefix(&[1001, 1002], &[1001, 1002]), 2);
    assert_eq!(prefix(&[1001, 1002], &[1003, 1002]), 0);
    assert_eq!(prefix(&[34, 2], &[34, 2]), 1);
}

#[test]
#[ignore = "requires NC_MODEL and NC_REFERENCE from nc_fixed_sequence"]
fn nc_mtp_rollback() -> Result<()> {
    unsafe extern "C" {
        fn nc_copy_logits(s: Ptr, host: *mut f32) -> i32;
    }
    let path = std::env::var_os("NC_MODEL").ok_or("NC_MODEL")?;
    let expected = std::fs::read(std::env::var_os("NC_REFERENCE").ok_or("NC_REFERENCE")?)?;
    let mut loader = Loader::open(Path::new(&path))?;
    loader.depth = 2;
    loader.bind(None)?;
    let mut session = Session::new(loader, None)?;
    session.graphs = Some([None, None]);
    let ids: Vec<u32> = (0..32)
        .map(|i| if i == 0 { 1 } else { 1000 + i * 7919 })
        .collect();
    let mut gpu = vec![0f32; 262144];
    // Force each branch on fixed teacher inputs and check the continuation too.
    for (depth, accepted) in [(1, 0), (1, 1), (2, 0), (2, 1), (2, 2)].into_iter().cycle() {
        let i = session.pos as usize;
        if i + depth >= ids.len() {
            break;
        }
        session.prompt_batch(&ids[i..=i + depth], &|| false)?;
        session.verify_head(depth + 1)?;
        for j in 0..=depth {
            ok(unsafe {
                nc_copy_logits(
                    session.scratch.0.byte_add(j * nc_temp_bytes()),
                    gpu.as_mut_ptr(),
                )
            })?;
            let start = (i + j) * gpu.len() * 4;
            assert!(
                gpu.iter()
                    .zip(expected[start..start + gpu.len() * 4].chunks_exact(4))
                    .all(|(v, b)| v.to_le_bytes() == b),
                "logits mismatch at {} width {}",
                i + j,
                depth + 1
            );
        }
        session.rollback(depth, accepted)?;
    }
    Ok(())
}

// Count the union of target key rows scanned once for the entire
// verification group. The draft model still scans one query at a time.
#[cfg(test)]
fn decode_rows(pos: usize, depth: usize, fork: bool) -> [usize; 2] {
    let layers = PATTERN.iter().filter(|&&op| op == b'*').count();
    let scanned = |n| if n > 2048 { n } else { 0 };
    let mut index = scanned(pos + depth + 1) * layers;
    let mut kv = 0;
    for j in 0..=depth {
        kv += (pos + j + 1 - usize::from(fork && j == 2)).min(2048) * layers;
    }
    for j in 0..depth - usize::from(fork) {
        kv += (pos + j).min(2048);
        index += scanned(pos + j);
    }
    [kv, index]
}
#[test]
fn nc_shared_decode_rows() {
    assert_eq!(decode_rows(2047, 0, false), [2048 * 8, 0]);
    assert_eq!(
        decode_rows(4096, 2, false),
        [2048 * 26, 4099 * 8 + 4096 + 4097]
    );
    assert_eq!(decode_rows(4096, 2, true), [2048 * 25, 4099 * 8 + 4096]);
}

// Dense-equivalent matrix payload after the first token of each turn. Count one
// read per batched projection, but one set of routed experts per position.
// This is not a DRAM counter: it excludes vector weights, embeddings, KV,
// recurrent state, activations, cache effects and transaction granularity.
#[cfg(test)]
impl Session {
    pub(super) fn report_weight_reads(&self, emitted: usize, seconds: f64, skipped: Option<u64>) {
        let model = &self.model;
        let size = |p: Ptr| {
            if p.is_null() {
                0
            } else {
                model._buffers.iter().find(|b| b.0 == p).unwrap().1
            }
        };
        let mixer = |m: &Mixer| {
            if !m.low[0].is_null() {
                let controls = if m.q.is_null() {
                    size(m.beta) + size(m.decay)
                } else {
                    0
                };
                return size(m.o) + controls + m.low.iter().copied().map(size).sum::<usize>();
            }
            [m.q, m.k, m.v, m.o, m.gate, m.beta, m.decay]
                .map(size)
                .iter()
                .sum::<usize>()
        };
        let feed = |f: &Feed| {
            if !f.low_in.is_null() {
                return [f.low_in, f.low_out, f.router, f.down, f.up]
                    .map(size)
                    .iter()
                    .sum::<usize>();
            }
            [f.input, f.output, f.router, f.down, f.up, f.offsets]
                .map(size)
                .iter()
                .sum::<usize>()
        };
        let routed = |f: &Feed| (size(f.first) + size(f.second)) / 512 * 10;
        let calls = self.decode_calls;
        let positions = calls + self.proposed;
        let mut fixed = 0;
        let mut experts = 0;
        let mut index_weights = 0;
        let index = |m: &Mixer| size(m.iq) + size(m.ik) + size(m.iw);
        for stage in &model.stages {
            if let Some(m) = &stage.mixer {
                fixed += mixer(m) * calls;
                index_weights += index(m) * calls;
            }
            if let Some(f) = &stage.feed {
                fixed += feed(f) * calls;
                experts += routed(f) * positions;
            }
        }
        let draft_steps = self.proposed - self.branches;
        let primes = self.accepted + calls - self.verified_batches;
        let mut draft = 0;
        if let Some(m) = &model.mtp {
            index_weights += index(&m.mixer) * draft_steps + size(m.mixer.ik) * primes;
            draft =
                (size(m.linear) + mixer(&m.mixer) + feed(&m.feed) + routed(&m.feed)) * draft_steps;
            draft += (size(m.linear) + size(m.mixer.k) + size(m.mixer.v)) * primes;
        }
        // The selected subset uses the mean encoded row size as an estimate.
        // Screening shares the Q2 matrix across the batch. Reranking reads
        // a separate set of original rows for every verified position.
        let target_head = if model.screen.is_null() {
            size(model.head) * calls
        } else {
            size(model.screen) * calls + size(model.head) * 4096 / 262144 * positions
        };
        let head = target_head
            + size(model.head) * unsafe { nc_draft_rows() } as usize / 262144 * draft_steps;
        let bytes = fixed + experts + head + draft;
        let per = |n: usize| n as f64 / 1e9 / emitted as f64;
        if emitted > 0 && seconds > 0.0 {
            if let Some(skipped) = skipped {
                let saved = skipped as f64 / 1e9 / emitted as f64;
                eprintln!(
                    "instrumented run, skipped expert payload GB/token={saved:.5} logical matrix GB/token after skipping={:.5}",
                    per(bytes) - saved
                );
            }
            // attention_dot reads each key once for sixteen heads.
            // attend<2,2048> shares each value between two of the sixteen heads.
            let kv = self.attention_rows[0] * 512 * 4;
            eprintln!(
                "attention logical GB/token KV_once_per_query={:.4} KV_grouped_reads={:.4} index_keys_min={:.4} index_keys_max={:.4} index_matrices_upper_bound={:.4}",
                per(kv),
                per(kv / 2 * (1 + 8)),
                per(self.attention_rows[1] * 113 * 4),
                per(self.attention_rows[1] * KEY_ROW_BYTES),
                per(index_weights)
            );
            eprintln!(
                "matrix payload (logical, before zero skipping) outputs={emitted} calls={calls} positions={positions} GB/token={:.4} fixed={:.4} experts={:.4} head={:.4} draft_excl_head={:.4} GB/s={:.2}",
                per(bytes),
                per(fixed),
                per(experts),
                per(head),
                per(draft),
                bytes as f64 / 1e9 / seconds
            );
        }
    }
}
