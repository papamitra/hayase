"""Create a disposable instrumented src/ tree for R9700 timeline runs.

Run from the repository root with an unused path, e.g.
python3 tools/r9700_instrument.py /tmp/trace-build/src
Build with the usual HIP manifest and run with rocprofv3 --kernel-trace
--memory-copy-trace and Hayase --timing. Pass stderr to r9700_profile.py
via --timing. Use synthetic inputs only. Never benchmark TPS with this build.
"""
import argparse
from pathlib import Path
import re
import shutil

TARGETS = {
    "packed_gpu": ("route_experts", "route_window", "finish_expert_read"),
    "packed_gpu/host_experts": ("upload_host_batch",),
    "packed_gpu/prefetch": ("upload",),
    "models/deepseek41/prefill": ("route_batch",),
}

SPAN = """
pub(crate) struct Span(&'static str, u64);
fn stamp() -> u64 {
    unsafe {
        let mut t = std::mem::zeroed();
        assert_eq!(libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t), 0);
        (t.tv_sec * 1_000_000_000 + t.tv_nsec) as u64
    }
}
pub(crate) fn span(name: &'static str) -> Span {
    Span(name, stamp())
}
impl Drop for Span {
    fn drop(&mut self) {
        let end = stamp();
        if end - self.1 > 5000 {
            eprintln!("RDT {} {} {}", self.0, self.1, end);
        }
    }
}
"""


def instrument(dst):
    src = Path("src").resolve()
    if dst.resolve().is_relative_to(src):
        raise ValueError("destination inside source")
    shutil.copytree(src, dst)
    for module, names in TARGETS.items():
        path = dst / (module + ".rs")
        text = path.read_text()
        for name in names:
            match, = re.finditer(r"\bfn " + name + r"\b[^{]*\{", text)
            i = match.end()
            code = f'\n        let _span = crate::packed_gpu::span("{name}");'
            text = text[:i] + code + text[i:]
        path.write_text(text + (SPAN if module == "packed_gpu" else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dst", type=Path)
    instrument(parser.parse_args().dst)
