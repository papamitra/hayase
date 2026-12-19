//! Shared entry point for the model-specific HTTP servers.
#[cfg(feature = "server")]
#[path = "main.rs"]
mod deepseek;

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    #[cfg(feature = "nc-server")]
    {
        let mut args = std::env::args_os().skip(1);
        let first = args.next();
        if first.is_none() || first.as_deref() == Some(std::ffi::OsStr::new("--help")) {
            println!(
                "Set HAYASE_API_KEY and run hayase-server --nc MODEL_DIR [--graph] [--mtp 0|1|2] [--uncensor FILE]"
            );
            #[cfg(not(feature = "server"))]
            return Ok(());
        }
        if first.as_deref() == Some(std::ffi::OsStr::new("--nc")) {
            let dir = args.next().ok_or("--nc requires MODEL_DIR")?;
            let mut options = [dir, "--serve".into()].into_iter().chain(args);
            hayase::models::dispatch(first.as_deref(), &mut options, &mut std::io::sink())?;
            return Ok(());
        }
    }
    #[cfg(feature = "server")]
    return deepseek::start();
    #[cfg(not(feature = "server"))]
    Err("use --nc MODEL_DIR with nc-server or build with the server feature for DeepSeek".into())
}
