//! Sample the current cgroup at most four times per second. Missing PSI
//! counters leave the normal two-slot reader alone.
use std::{
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

pub(super) fn group() -> Option<PathBuf> {
    let groups = fs::read_to_string("/proc/self/cgroup").ok()?;
    let path = groups.lines().find_map(|l| l.strip_prefix("0::/"))?;
    if path.split('/').any(|p| p == "..") {
        return None;
    }
    Some(Path::new("/sys/fs/cgroup").join(path))
}

#[derive(Default)]
struct Sample {
    memory: u64,
    io: u64,
    high: u64,
    scanned: u64,
}

fn counter(path: &Path, file: &str, prefix: &str, key: &str) -> u64 {
    fs::read_to_string(path.join(file))
        .ok()
        .and_then(|text| {
            text.lines()
                .find_map(|line| line.strip_prefix(prefix))?
                .split_whitespace()
                .find_map(|v| v.strip_prefix(key))?
                .parse()
                .ok()
        })
        .unwrap_or(0)
}

impl Sample {
    fn read(dir: &Path) -> Self {
        Self {
            memory: counter(dir, "memory.pressure", "some ", "total="),
            io: counter(dir, "io.pressure", "some ", "total="),
            high: counter(dir, "memory.events", "high ", ""),
            scanned: counter(dir, "memory.stat", "pgscan_direct ", ""),
        }
    }
    fn delta(&self, prev: &Self) -> Self {
        Self {
            memory: self.memory.saturating_sub(prev.memory),
            io: self.io.saturating_sub(prev.io),
            high: self.high.saturating_sub(prev.high),
            scanned: self.scanned.saturating_sub(prev.scanned),
        }
    }
    fn stressed(&self, elapsed: Duration) -> bool {
        self.high > 0 || (self.scanned > 0 && self.memory as u128 * 20 >= elapsed.as_micros())
    }
}

pub(super) struct Pressure {
    dir: PathBuf,
    previous: Sample,
    checked: Instant,
    pub(super) limited: bool,
}

impl Pressure {
    pub(super) fn new() -> Option<Self> {
        let dir = group()?;
        Some(Self {
            previous: Sample::read(&dir),
            dir,
            checked: Instant::now(),
            limited: false,
        })
    }
    pub(super) fn refresh(&mut self, profile: Option<&mut super::GpuProfile>) {
        let elapsed = self.checked.elapsed();
        if elapsed < Duration::from_millis(250) {
            return;
        }
        let current = Sample::read(&self.dir);
        let d = current.delta(&self.previous);
        self.limited = d.stressed(elapsed);
        self.checked = Instant::now();
        self.previous = current;
        if let Some(p) = profile {
            p.memory_pressure_us += d.memory;
            p.io_pressure_us += d.io;
            p.memory_high_events += d.high;
            p.direct_scan_pages += d.scanned;
            p.read_ahead_throttles += u64::from(self.limited);
        }
    }
}

#[test]
fn limit_only_under_reclaim_or_high_events() {
    let period = Duration::from_millis(250);
    let old = Sample::default();
    let mut new = Sample {
        memory: 13_000,
        io: 42_000,
        ..Sample::default()
    };
    assert!(!new.stressed(period));
    new.scanned = 1;
    assert!(new.delta(&old).stressed(period));
    assert!(!new.delta(&new).stressed(period));
    assert!(
        Sample {
            high: 1,
            ..Sample::default()
        }
        .stressed(period)
    );
}
