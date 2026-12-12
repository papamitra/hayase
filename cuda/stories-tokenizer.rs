//! Tokenizer for the scored vocabulary exported with llama2.c Stories260K.
use std::cmp::Ordering;
use std::io::{self, Read};

use super::{CONTEXT, VOCAB};

pub const BOS: usize = 1;
pub const EOS: usize = 2;
const FIRST_BYTE: usize = 3;
const BYTE_COUNT: usize = 256;

struct Piece {
    bytes: Vec<u8>,
    score: f32,
}

pub struct Tokenizer {
    pieces: Vec<Piece>,
    sorted_ids: Vec<usize>,
    max_piece_bytes: usize,
}

impl Tokenizer {
    pub fn read(bytes: &[u8]) -> io::Result<Self> {
        // The first word is the exporter’s maximum token length.
        let mut reader = bytes.get(4..).ok_or(io::ErrorKind::UnexpectedEof)?;
        let mut pieces = Vec::with_capacity(VOCAB);
        for _ in 0..VOCAB {
            let mut entry = [0; 8];
            reader.read_exact(&mut entry)?;
            let score = f32::from_le_bytes(entry[..4].try_into().unwrap());
            let length = u32::from_le_bytes(entry[4..].try_into().unwrap()) as usize;
            let (piece, remaining) = reader
                .split_at_checked(length)
                .ok_or(io::ErrorKind::UnexpectedEof)?;
            pieces.push(Piece {
                bytes: piece.to_vec(),
                score,
            });
            reader = remaining;
        }
        if !reader.is_empty()
            || (0..BYTE_COUNT).any(|byte| {
                let mut utf8 = [0; 2];
                let expected = char::from(byte as u8).encode_utf8(&mut utf8);
                pieces[FIRST_BYTE + byte].bytes != expected.as_bytes()
            })
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "expected the Stories260K vocabulary with 256 byte fallback tokens",
            ));
        }

        let mut sorted_ids: Vec<_> = (0..VOCAB).collect();
        sorted_ids.sort_by(|&a, &b| pieces[a].bytes.cmp(&pieces[b].bytes));
        let max_piece_bytes = pieces.iter().map(|piece| piece.bytes.len()).max().unwrap();
        Ok(Self {
            pieces,
            sorted_ids,
            max_piece_bytes,
        })
    }

    fn lookup(&self, bytes: &[u8]) -> Option<usize> {
        // Some pieces occur twice. Match the reference's midpoint lookup on stable-sorted IDs.
        let mut candidates = self.sorted_ids.as_slice();
        while !candidates.is_empty() {
            let middle = candidates.len() / 2;
            let id = candidates[middle];
            match self.pieces[id].bytes.as_slice().cmp(bytes) {
                Ordering::Less => candidates = &candidates[middle + 1..],
                Ordering::Greater => candidates = &candidates[..middle],
                Ordering::Equal => return Some(id),
            }
        }
        None
    }

    pub fn max_prompt_bytes(&self) -> usize {
        // Beyond this size even the longest vocabulary piece cannot fit the context.
        self.max_piece_bytes * (CONTEXT - 1)
    }

    pub fn encode(&self, prompt: &str) -> Vec<usize> {
        let mut tokens = vec![BOS];
        if prompt.is_empty() {
            return tokens;
        }

        // Match the checkpoint tokenizer's dummy space and Unicode byte fallback.
        for ch in std::iter::once(' ').chain(prompt.chars()) {
            let mut utf8 = [0; 4];
            let bytes = ch.encode_utf8(&mut utf8).as_bytes();
            if let Some(id) = self.lookup(bytes) {
                tokens.push(id);
            } else {
                tokens.extend(bytes.iter().map(|&byte| FIRST_BYTE + usize::from(byte)));
            }
        }

        // Each pass merges the highest-scoring adjacent pair, preferring the leftmost tie.
        let mut pair = Vec::with_capacity(2 * self.max_piece_bytes);
        loop {
            let mut best_score = f32::NEG_INFINITY;
            let mut best = None;
            for (index, adjacent) in tokens.windows(2).enumerate().skip(1) {
                pair.clear();
                pair.extend_from_slice(&self.pieces[adjacent[0]].bytes);
                pair.extend_from_slice(&self.pieces[adjacent[1]].bytes);
                if let Some(id) = self.lookup(&pair)
                    && self.pieces[id].score > best_score
                {
                    best = Some((index, id));
                    best_score = self.pieces[id].score;
                }
            }
            let Some((index, id)) = best else { break };
            tokens[index] = id;
            tokens.remove(index + 1);
        }
        tokens
    }

    pub fn append_piece(&self, output: &mut Vec<u8>, previous: usize, token: usize) {
        let piece = &self.pieces[token].bytes;
        let piece = if previous == BOS {
            piece.strip_prefix(b" ").unwrap_or(piece)
        } else {
            piece
        };
        if !matches!(piece, [byte] if byte.is_ascii_control() && !matches!(byte, b'\t'..=b'\r')) {
            output.extend_from_slice(piece);
        }
    }
}
