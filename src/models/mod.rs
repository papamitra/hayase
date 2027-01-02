#[cfg(all(feature = "model-muse", feature = "cuda"))]
mod muse;
#[cfg(feature = "muse-server")]
pub use muse::server::serve as serve_muse;
#[cfg(feature = "model-nemochonk")]
mod nemochonk;
use std::{
    ffi::{OsStr, OsString},
    io::Write,
};

#[cfg(all(feature = "model-deepseek41", any(feature = "hip", feature = "cuda")))]
pub mod deepseek41;

#[cfg(feature = "model-deepseek41")]
#[path = "deepseek41/config.rs"]
mod config;

/// Dispatch a model command, leaving the remaining arguments untouched for shared commands.
pub fn dispatch(
    command: Option<&OsStr>,
    args: &mut impl Iterator<Item = OsString>,
    output: &mut impl Write,
) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
    #[cfg(feature = "model-muse")]
    if command == Some(OsStr::new("--muse")) {
        #[cfg(feature = "cuda")]
        {
            muse::run(args, output)?;
            return Ok(true);
        }
        #[cfg(not(feature = "cuda"))]
        return Err("Muse requires CUDA".into());
    }
    #[cfg(feature = "model-nemochonk")]
    if command == Some(OsStr::new("--nc")) {
        #[cfg(any(feature = "cuda", feature = "nc-hip-server"))]
        {
            nemochonk::gpu::decode::run(args, output)?;
            return Ok(true);
        }
        #[cfg(not(any(feature = "cuda", feature = "nc-hip-server")))]
        return Err("NC requires CUDA or nc-hip-server".into());
    }
    #[cfg(feature = "model-nemochonk")]
    if command == Some(OsStr::new("--nc-probe")) {
        nemochonk::probe(args, output)?;
        return Ok(true);
    }
    #[cfg(feature = "model-deepseek41")]
    if matches!(
        command.and_then(OsStr::to_str),
        Some("--config" | "--print-config")
    ) {
        let input = command
            .into_iter()
            .map(OsStr::to_owned)
            .chain(args)
            .collect();
        match config::resolve(input)? {
            config::Action::Print(text) => write!(output, "{text}")?,
            config::Action::Run(argv) => {
                let mut flags = argv.into_iter();
                let first = flags.next();
                return dispatch_legacy(first.as_deref(), &mut flags, output);
            }
        }
        return Ok(true);
    }
    dispatch_legacy(command, args, output)
}

fn dispatch_legacy(
    command: Option<&OsStr>,
    args: &mut impl Iterator<Item = OsString>,
    output: &mut impl Write,
) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
    match command.and_then(OsStr::to_str) {
        Some(flag @ ("--ds41-import-counts" | "--ds41" | "--ds41-text" | "--ds41-batch")) => {
            #[cfg(all(feature = "model-deepseek41", any(feature = "hip", feature = "cuda")))]
            {
                use deepseek41::cli::InputMode;

                if flag == "--ds41-import-counts" {
                    deepseek41::cli::import_counts(args)?;
                    return Ok(true);
                }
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

#[cfg(any(
    feature = "server",
    all(feature = "model-deepseek41", any(feature = "hip", feature = "cuda"))
))]
pub mod session;

#[cfg(feature = "server")]
pub mod chat;

#[cfg(all(feature = "server", feature = "model-deepseek41"))]
#[path = "deepseek41/chat.rs"]
mod ds41_chat;

#[cfg(feature = "server")]
pub fn serve(
    args: Vec<OsString>,
    session: &mut dyn session::Session,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    #[cfg(all(feature = "model-deepseek41", any(feature = "hip", feature = "cuda")))]
    {
        let config::Action::Run(argv) = config::resolve_for(args, true)? else {
            return Err("expected a model configuration".into());
        };
        let mut flags = argv.into_iter();
        if flags.next().as_deref() != Some(OsStr::new("--ds41-batch")) {
            return Err("server requires batch mode".into());
        }
        deepseek41::cli::run_session(
            flags,
            deepseek41::cli::InputMode::Batch,
            std::io::sink(),
            Some(session),
        )
    }
    #[cfg(not(all(feature = "model-deepseek41", any(feature = "hip", feature = "cuda"))))]
    {
        let _ = (args, session);
        Err("build hayase-server with --features server,cuda or server,hip".into())
    }
}

#[cfg(any(
    feature = "nc-server",
    feature = "nc-hip-server",
    all(feature = "server", feature = "model-deepseek41")
))]
mod image_cache;
