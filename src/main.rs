use std::collections::BTreeMap;
use std::env;
use std::io::{self, IsTerminal, Read, Write};
use std::path::Path;

use hayase::gguf::Gguf;
use hayase::models;

use tokenizers::Tokenizer;

const FIXED_TOKENS: &[(u32, &str)] = &[(1, "Hello"), (2, ", world"), (3, "!")];

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    #[cfg(feature = "hip")]
    if env::var_os("HSA_ENABLE_MWAITX").is_none() {
        use std::os::unix::process::CommandExt;
        use std::process::Command;

        // ROCr can read its settings before main. Re-exec once with the default
        // in the initial environment, keeping the same PID and standard streams.
        let mut args = env::args_os();
        // Linux derives the process name from the path passed to exec.
        let mut command = Command::new(env::current_exe()?);
        if let Some(name) = args.next() {
            command.arg0(name);
        }
        command.env("HSA_ENABLE_MWAITX", "0").args(args);
        return Err(command.exec().into());
    }

    let mut args = env::args_os().skip(1);
    let stdin = io::stdin();
    let mut output = io::stdout().lock();

    let command = args.next();
    if models::dispatch(command.as_deref(), &mut args, &mut output)? {
        return Ok(());
    }
    if command
        .as_deref()
        .is_some_and(|arg| arg == "--inspect-gguf")
    {
        let path = args
            .next()
            .ok_or("--inspect-gguf requires the first shard path")?;
        if args.next().is_some() {
            return Err("--inspect-gguf takes one path".into());
        }
        let model = Gguf::open(Path::new(&path))?;
        let architecture = model
            .metadata
            .get("general.architecture")
            .and_then(|value| value.as_str())
            .unwrap_or("unknown");
        writeln!(output, "architecture: {architecture}")?;
        writeln!(output, "shards: {}", model.shard_count())?;
        writeln!(output, "tensors: {}", model.tensors.len())?;
        let mut types = BTreeMap::new();
        for tensor in model.tensors.values() {
            *types.entry(tensor.kind).or_insert(0) += 1;
        }
        for (kind, count) in types {
            writeln!(output, "{kind:?}: {count}")?;
        }
        return Ok(());
    }
    if command.as_deref().is_some_and(|arg| arg == "--tokenizer") {
        let path = args.next().ok_or("--tokenizer requires a path")?;
        if args.next().is_some() {
            return Err("pass the prompt on standard input when using --tokenizer".into());
        }
        let tokenizer = Tokenizer::from_file(path)?;
        let mut prompt = String::new();
        stdin.lock().read_to_string(&mut prompt)?;
        let encoding = tokenizer.encode(prompt, false)?;
        writeln!(output, "input_token_ids: {:?}", encoding.get_ids())?;
    } else if !stdin.is_terminal() {
        io::copy(&mut stdin.lock(), &mut io::sink())?;
    }

    for &(_, text) in FIXED_TOKENS {
        write!(output, "{text}")?;
    }
    let token_ids: Vec<_> = FIXED_TOKENS.iter().map(|&(id, _)| id).collect();
    writeln!(output, "\ntoken_ids: {token_ids:?}")?;
    Ok(())
}
