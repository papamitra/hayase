"""Create a disposable instrumented src/ tree for R9700 timeline runs.

Run from the repository root with an unused path, e.g.
python3 tools/r9700_instrument.py /tmp/trace-build/src
Build with the usual HIP manifest and run with rocprofv3 --kernel-trace
--memory-copy-trace and Hayase --timing. Pass stderr to r9700_profile.py
via --timing. Use synthetic inputs only. Never benchmark TPS with this build.
Add --handoffs for router readback, SSD notification and route submission
intervals. For multiple turns pass stderr to r9700_decode_gaps.py --stages.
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


def add_handoffs(dst):
    """Time the existing receiver without introducing a second synchronization."""
    path = dst / "packed_gpu/prefetch.rs"
    text = path.read_text()
    for needle, replacement in [
        ("struct Response {", "struct Response {\n    notify_ns: u64,"),
        (".send(Ok(Response {", ".send(Ok(Response {\n                    notify_ns: super::stamp(),"),
        ("let response = self\n            .responses",
         "let wait_ns = super::stamp();\n        let response = self\n            .responses"),
        ('"expert read-ahead worker stopped"))??;', '''"expert read-ahead worker stopped"))??;
        let received_ns = super::stamp();
        let cut = response.notify_ns.clamp(wait_ns, received_ns);
        eprintln!("RDT finish_expert_read {wait_ns} {received_ns}\\nRDT before_notify {wait_ns} {cut}\\nRDT after_notify {cut} {received_ns}");'''),
    ]:
        if text.count(needle) != 1:
            raise ValueError("unexpected expert reader implementation")
        text = text.replace(needle, replacement)
    path.write_text(text)

    path = dst / "packed_gpu.rs"
    text = path.read_text()
    read = "self.download_bytes(selected, choices.as_mut_ptr().cast(), choice_bytes)?;"
    if text.count(read) != 2:
        raise ValueError("expected scalar and batched router downloads")
    path.write_text(text.replace(read, f'''let read_ns = stamp();
        {read}
        eprintln!("RDT router_readback {{read_ns}} {{}}", stamp());'''))


def instrument(dst, handoffs=False):
    src = Path("src").resolve()
    if dst.resolve().is_relative_to(src):
        raise ValueError("destination inside source")
    shutil.copytree(src, dst)
    targets = dict(TARGETS)
    if handoffs:
        # Time recv() itself, excluding the logging and processing of its result.
        targets["packed_gpu"] = tuple(n for n in targets["packed_gpu"] if n != "finish_expert_read")
        targets["packed_gpu/prefill"] = ("upload_expert_routes",)
        add_handoffs(dst)
    for module, names in targets.items():
        path = dst / (module + ".rs")
        text = path.read_text()
        for name in names:
            match, = re.finditer(r"\bfn " + name + r"\b[^{]*\{", text)
            i = match.end()
            code = f'\n        let _span = crate::packed_gpu::span("{name}");'
            text = text[:i] + code + text[i:]
        if module == "packed_gpu":
            # Short copies and already-ready reads matter in the detailed trace.
            text += SPAN.replace("> 5000", "> 0") if handoffs else SPAN
        path.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dst", type=Path)
    parser.add_argument("--handoffs", action="store_true",
                        help="time router reads, SSD notifications and route submission")
    args = parser.parse_args()
    instrument(args.dst, args.handoffs)
