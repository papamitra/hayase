//! Shared entry point for the model-specific HTTP servers.
#[cfg(feature = "server")]
#[path = "main.rs"]
mod deepseek;

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    #[cfg(feature = "muse-server")]
    if std::env::args_os().nth(1).is_none_or(|arg| arg == "--help") {
        println!(
            "Set HAYASE_API_KEY and run hayase-server --muse MODEL_DIR [--uncensor FILE.npz]. DFlash-2 loads from MODEL_DIR/assistant when present."
        );
        #[cfg(not(any(feature = "server", feature = "nc-server", feature = "nc-hip-server")))]
        return Ok(());
    }
    #[cfg(feature = "muse-server")]
    if std::env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("--muse")) {
        let mut args = std::env::args_os().skip(2);
        let dir = args.next().ok_or("--muse requires MODEL_DIR")?;
        let edit = match args.next() {
            None => None,
            Some(flag) if flag == "--uncensor" => {
                Some(args.next().ok_or("--uncensor requires FILE.npz")?)
            }
            _ => return Err("expected --muse MODEL_DIR [--uncensor FILE.npz]".into()),
        };
        if args.next().is_some() {
            return Err("unexpected Muse options".into());
        }
        return hayase::models::serve_muse(&dir, edit.as_deref());
    }
    #[cfg(any(feature = "nc-server", feature = "nc-hip-server"))]
    {
        let mut args = std::env::args_os().skip(1);
        let first = args.next();
        if first.is_none() || first.as_deref() == Some(std::ffi::OsStr::new("--help")) {
            println!(
                "Set HAYASE_API_KEY and run hayase-server --nc MODEL_DIR [--no-graph] [--mtp 0|1|2] [--uncensor FILE]. Defaults: graph enabled, MTP depth 2."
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
    Err("use --muse MODEL_DIR with muse-server, --nc MODEL_DIR with nc-server or nc-hip-server, or build with the server feature for DeepSeek".into())
}
