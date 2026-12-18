use super::Result;
use base64::{Engine, engine::general_purpose::STANDARD};
use fancy_regex::Regex;
use serde::Deserialize;
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    io::Write,
    path::Path,
};

#[derive(Deserialize)]
struct Config {
    pattern: String,
    default_num_special_tokens: usize,
    default_vocab_size: usize,
}
#[derive(Deserialize)]
struct Entry {
    rank: usize,
    token_bytes: String,
}
#[derive(Deserialize)]
struct Special {
    rank: usize,
    token_str: String,
}
#[derive(Deserialize)]
struct File {
    special_tokens: Vec<Special>,
    config: Config,
    vocab: Vec<Entry>,
}
pub(super) struct Tekken {
    pattern: Regex,
    ranks: HashMap<Vec<u8>, u32>,
    bytes: Vec<Vec<u8>>,
    offset: u32,
}
impl Tekken {
    pub(super) fn token_bytes(&self, id: u32) -> Result<&[u8]> {
        self.bytes
            .get(id.checked_sub(self.offset).ok_or("control token")? as usize)
            .map(Vec::as_slice)
            .ok_or_else(|| "invalid token".into())
    }
    pub(super) fn load(path: &Path) -> Result<Self> {
        let file: File = serde_json::from_slice(&std::fs::read(path)?)?;
        for (id, text) in [
            (1, "<s>"),
            (2, "</s>"),
            (3, "[INST]"),
            (4, "[/INST]"),
            (34, "[THINK]"),
            (35, "[/THINK]"),
            (36, "[MODEL_SETTINGS]"),
            (37, "[/MODEL_SETTINGS]"),
        ] {
            if !file
                .special_tokens
                .iter()
                .any(|t| t.rank == id && t.token_str == text)
            {
                return Err("unsupported NC control tokens".into());
            }
        }
        let cfg = file.config;
        if cfg.default_num_special_tokens != 1000
            || cfg.default_vocab_size != 262144
            || file.vocab.len() != 261144
        {
            return Err("unsupported NC vocabulary".into());
        }
        let mut ranks = HashMap::with_capacity(file.vocab.len());
        let mut bytes = Vec::with_capacity(file.vocab.len());
        for entry in file.vocab {
            let data = STANDARD.decode(entry.token_bytes)?;
            if entry.rank != bytes.len()
                || data.is_empty()
                || ranks.insert(data.clone(), entry.rank as u32).is_some()
            {
                return Err("invalid Tekken rank".into());
            }
            bytes.push(data);
        }
        for i in 0..=255u8 {
            if !ranks.contains_key(&[i][..]) {
                return Err("missing byte fallback".into());
            }
        }
        Ok(Self {
            pattern: Regex::new(&cfg.pattern)?,
            ranks,
            bytes,
            offset: cfg.default_num_special_tokens as u32,
        })
    }
    pub(super) fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = vec![];
        let mut pos = 0;
        for m in self.pattern.find_iter(text) {
            let m = m?;
            if m.start() != pos {
                return Err("Tekken pattern skipped input".into());
            }
            self.piece(m.as_str().as_bytes(), &mut ids);
            pos = m.end();
        }
        if pos != text.len() {
            return Err("incomplete Tekken tokenization".into());
        }
        Ok(ids)
    }
    pub(super) fn chat(&self, text: &str, effort: &str) -> Result<Vec<u32>> {
        if !matches!(effort, "low" | "high" | "max") {
            return Err("NC reasoning effort must be low, high or max".into());
        }
        let mut ids = vec![1, 36];
        ids.extend(self.encode(&format!(r#"{{"reasoning_effort": "{effort}"}}"#))?);
        ids.extend([37, 3]);
        ids.extend(self.encode(text)?);
        ids.push(4);
        Ok(ids)
    }
    fn piece(&self, s: &[u8], out: &mut Vec<u32>) {
        if let Some(rank) = self.ranks.get(s) {
            out.push(rank + self.offset);
            return;
        }
        let n = s.len();
        // Maintain adjacent byte spans. Rank ties merge from the left.
        let mut next: Vec<_> = (1..=n).collect();
        let mut prev: Vec<_> = (0..=n).map(|i| i.wrapping_sub(1)).collect();
        let mut queue = BinaryHeap::new();
        let offer = |i: usize, next: &[usize], q: &mut BinaryHeap<_>| {
            if i < n && next[i] < n {
                let end = next[next[i]];
                if let Some(&rank) = self.ranks.get(&s[i..end]) {
                    q.push(Reverse((rank, i, next[i], end)));
                }
            }
        };
        for i in 0..n {
            offer(i, &next, &mut queue)
        }
        while let Some(Reverse((_, i, j, end))) = queue.pop() {
            if next[i] != j || next[j] != end {
                continue;
            }
            next[i] = end;
            next[j] = usize::MAX;
            prev[end] = i;
            offer(prev[i], &next, &mut queue);
            offer(i, &next, &mut queue);
        }
        let mut i = 0;
        while i < n {
            out.push(self.ranks[&s[i..next[i]]] + self.offset);
            i = next[i];
        }
    }
}
pub(super) fn check(dir: &Path, out: &mut impl Write) -> Result<()> {
    let t = Tekken::load(&dir.join("tekken.json"))?;
    // tiktoken encode_ordinary with the checkpoint's Tekken pattern and ranks.
    let cases: &[(&str, &[u32])] = &[
        ("Hello, world!", &[21424, 1044, 7451, 1033]),
        ("日本語のテストです。", &[238579, 5760, 247718, 25895, 1362]),
        (
            "def foo(x):\n    return x + 12345678\n",
            &[
                2884, 54714, 3978, 3620, 1284, 1919, 1875, 1677, 1032, 1690, 20500, 26331, 1010,
            ],
        ),
        (
            "🙂 café  é\r\n\t  ",
            &[9895, 1153, 1130, 37862, 1032, 1294, 6872, 1013, 1010, 43977],
        ),
        ("[INST] <s>", &[1091, 213975, 1093, 1453, 1115, 1062]),
        ("", &[]),
    ];
    for &(s, expected) in cases {
        let ids = t.encode(s)?;
        let decoded: Vec<_> = ids
            .iter()
            .flat_map(|&id| t.bytes[(id - t.offset) as usize].iter().copied())
            .collect();
        if ids != expected || decoded != s.as_bytes() {
            return Err("NC tokenizer mismatch".into());
        }
    }
    // mistral-common 1.13.1, single user message without tools.
    for (effort, id) in [("low", 2358), ("high", 34037), ("max", 5332)] {
        let expected = [
            1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, id, 23665, 37, 3, 21424, 1044,
            7451, 1033, 4,
        ];
        if t.chat("Hello, world!", effort)? != expected {
            return Err("NC chat template mismatch".into());
        }
    }
    if t.chat(" 日本語のテストです。 ", "high")?
        != [
            1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 72127,
            54456, 5760, 247718, 25895, 1362, 1032, 4,
        ]
    {
        return Err("NC Japanese chat mismatch".into());
    }
    writeln!(out, "Tekken chat: 4 reference checks passed")?;
    writeln!(
        out,
        "Tekken ordinary text: {} ID and byte checks passed",
        cases.len()
    )?;
    Ok(())
}
