// Linux host memory shared by GGUF caches and GB10 resident models.
use std::{
    fs,
    path::{Path, PathBuf},
};
pub(crate) fn group() -> Option<PathBuf> {
    let groups = fs::read_to_string("/proc/self/cgroup").ok()?;
    let path = groups.lines().find_map(|l| l.strip_prefix("0::/"))?;
    if path.split('/').any(|p| p == "..") {
        return None;
    }
    Some(Path::new("/sys/fs/cgroup").join(path))
}

pub(crate) fn host_available() -> usize {
    let mut available = fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|info| {
            info.lines()
                .find_map(|line| line.strip_prefix("MemAvailable:"))?
                .split_whitespace()
                .next()?
                .parse::<usize>()
                .ok()?
                .checked_mul(1024)
        })
        .unwrap_or(0);
    let root = Path::new("/sys/fs/cgroup");
    if let Some(path) = group() {
        for dir in path.ancestors().take_while(|d| d.starts_with(root)) {
            let number = |name| {
                fs::read_to_string(dir.join(name))
                    .ok()?
                    .trim()
                    .parse::<usize>()
                    .ok()
            };
            if let Some(used) = number("memory.current") {
                for limit in ["memory.max", "memory.high"].into_iter().filter_map(number) {
                    available = available.min(limit.saturating_sub(used));
                }
            }
        }
    }
    available
}
