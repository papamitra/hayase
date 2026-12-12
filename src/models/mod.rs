use std::{
    ffi::{OsStr, OsString},
    io::Write,
};

#[cfg(all(feature = "model-deepseek41", any(feature = "hip", feature = "cuda")))]
pub mod deepseek41;

/// Dispatch a model command, leaving the remaining arguments untouched for shared commands.
pub fn dispatch(
    command: Option<&OsStr>,
    args: &mut impl Iterator<Item = OsString>,
    output: &mut impl Write,
) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
    match command.and_then(OsStr::to_str) {
        Some(flag @ ("--ds41" | "--ds41-text" | "--ds41-batch")) => {
            #[cfg(all(feature = "model-deepseek41", any(feature = "hip", feature = "cuda")))]
            {
                use deepseek41::cli::InputMode;

                let mode = match flag {
                    "--ds41-text" => InputMode::Text,
                    "--ds41-batch" => InputMode::Batch,
                    _ => InputMode::TokenIds,
                };
                deepseek41::cli::run(args, mode, output)?;
                Ok(true)
            }
            #[cfg(not(all(feature = "model-deepseek41", any(feature = "hip", feature = "cuda"))))]
            {
                let _ = (flag, args, output);
                if cfg!(feature = "model-deepseek41") {
                    Err("DeepSeek requires a build with --features hip or --features cuda".into())
                } else {
                    Err("DeepSeek support is disabled; add model-deepseek41 and hip or cuda to --features".into())
                }
            }
        }
        _ => Ok(false),
    }
}
