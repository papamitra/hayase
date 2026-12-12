//! Small GPU inference runner for the public llama2.c Stories260K checkpoint.
use std::ffi::c_void;
use std::io::{self, Read, Write};
use std::{env, fs, ptr};

#[path = "stories-tokenizer.rs"]
mod tokenizer;
use tokenizer::{BOS, EOS, Tokenizer};

const HEADER: [i32; 7] = [64, 172, 5, 8, 4, 512, 512];
const VOCAB: usize = 512;
const CONTEXT: usize = 512;
const CACHE_FLOATS: usize = 2 * 5 * CONTEXT * 32;
const WEIGHT_FLOATS: usize =
    512 * 64 + 5 * (2 * 64 + 2 * 64 * 64 + 2 * 32 * 64 + 3 * 172 * 64) + 64 + 512 * 8;

unsafe extern "C" {
    fn stories_alloc(address: *mut *mut c_void, size: usize) -> i32;
    fn stories_free(address: *mut c_void);
    fn stories_upload(dst: *mut c_void, src: *const c_void, size: usize) -> i32;
    fn stories_download(dst: *mut c_void, src: *const c_void, size: usize) -> i32;
    fn stories_forward(
        weights: *const c_void,
        cache: *mut c_void,
        logits: *mut c_void,
        token: i32,
        position: i32,
    ) -> i32;
}

fn check(operation: &str, status: i32) -> io::Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(io::Error::other(format!(
            "{operation}: GPU runtime error {status}"
        )))
    }
}

struct DeviceBuffer(*mut c_void);

impl DeviceBuffer {
    fn new(bytes: usize) -> io::Result<Self> {
        let mut address = ptr::null_mut();
        check("allocate GPU memory", unsafe {
            stories_alloc(&mut address, bytes)
        })?;
        Ok(Self(address))
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        unsafe { stories_free(self.0) };
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let usage = "usage: stories-cuda|stories-hip CHECKPOINT TOK512_BIN OUTPUT_TOKENS [--prompt TEXT | --stdin]";
    let [checkpoint, vocabulary, steps, input @ ..] = args.as_slice() else {
        return Err(usage.into());
    };
    let steps: usize = steps.to_str().ok_or("invalid token limit")?.parse()?;
    if !(1..=CONTEXT).contains(&steps) {
        return Err("output token limit must be 1..=512".into());
    }

    let tokenizer = Tokenizer::read(&fs::read(vocabulary)?)?;
    let mut stdin_prompt = String::new();
    let prompt = match input {
        [] => "",
        [flag, prompt] if flag == "--prompt" => prompt.to_str().ok_or("prompt must be UTF-8")?,
        [flag] if flag == "--stdin" => {
            io::stdin()
                .lock()
                .take(tokenizer.max_prompt_bytes() as u64 + 1)
                .read_to_string(&mut stdin_prompt)?;
            &stdin_prompt
        }
        _ => return Err(usage.into()),
    };
    if prompt.len() > tokenizer.max_prompt_bytes() {
        return Err("prompt exceeds the 512-token context".into());
    }
    let prompt_tokens = tokenizer.encode(prompt);
    if prompt_tokens.len() > CONTEXT {
        return Err("prompt exceeds the 512-token context".into());
    }
    // Each generation step needs one input position, including the final prompt token.
    let prefill = prompt_tokens.len() - 1;
    let steps = steps.min(CONTEXT - prefill);

    let bytes = fs::read(checkpoint)?;
    let header: Vec<_> = bytes
        .iter()
        .copied()
        .take(28)
        .collect::<Vec<_>>()
        .chunks_exact(4)
        .map(|word| i32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    if header != HEADER || bytes.len() != 28 + WEIGHT_FLOATS * 4 {
        return Err("expected an FP32 llama2.c Stories260K checkpoint".into());
    }
    let weights = DeviceBuffer::new(WEIGHT_FLOATS * 4)?;
    let cache = DeviceBuffer::new(CACHE_FLOATS * 4)?;
    let device_logits = DeviceBuffer::new(VOCAB * 4)?;
    check("copy weights", unsafe {
        stories_upload(weights.0, bytes[28..].as_ptr().cast(), WEIGHT_FLOATS * 4)
    })?;

    let mut logits = [0.0_f32; VOCAB];
    let mut text = Vec::new();
    let mut token = BOS;
    for position in 0..prefill + steps {
        check("launch forward", unsafe {
            stories_forward(
                weights.0,
                cache.0,
                device_logits.0,
                token as i32,
                position as i32,
            )
        })?;
        if let Some(&next_prompt_token) = prompt_tokens.get(position + 1) {
            token = next_prompt_token;
            continue;
        }
        check("read logits", unsafe {
            stories_download(logits.as_mut_ptr().cast(), device_logits.0, VOCAB * 4)
        })?;
        if logits.iter().any(|value| !value.is_finite()) {
            return Err("model returned non-finite logits".into());
        }
        let next = (1..VOCAB).fold(0, |best, i| if logits[i] > logits[best] { i } else { best });
        if matches!(next, BOS | EOS) {
            break;
        }
        tokenizer.append_piece(&mut text, token, next);
        token = next;
    }
    writeln!(io::stdout().lock(), "{}", String::from_utf8_lossy(&text))?;
    Ok(())
}
