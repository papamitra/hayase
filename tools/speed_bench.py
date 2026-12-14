"""Single-stream Hayase PP4K, PP16K and decode benchmark. Run from the repo root."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def corpus():
    teams = ["Orchid", "Blue", "Mercury", "Maple", "Forest", "Quartz", "Iris"]
    sites = ["Osaka", "Busan", "Perth", "Seattle", "London", "Berlin", "Taipei", "Nagoya"]
    jobs = ["backup", "schema migration", "reindex", "restore", "deployment", "audit"]
    chat, reports = [], []
    for i in range(600):
        city = sites[i % len(sites)]
        team = teams[(i * 17 + i // 3) % len(teams)]
        job = jobs[(i * 13 + i // 7) % len(jobs)]
        size = 50 + (i * 7919 % 3001)
        count = 1 + (i * 157 % 93)
        chat.append(f"Q{i}: Who owns the {city} {job} for ticket {1000+i}?\n"
                    f"A: {team} has {count} nodes. The estimate is {size} seconds.\n")
        reports.append(f"On day {i+1}, the {team} team completed a {job} in {city}. "
                       f"The operation took {size} seconds across {count} nodes. "
                       f"System load peaked at {40+i*31%60} percent. "
                       f"Of {size*count} records, {i*i%97} required manual review.\n")
    code = "".join(Path("src/models/deepseek41", f).read_text(encoding="utf-8")
                   for f in ("cli.rs", "prefill.rs"))
    return [
        ("chat", "".join(chat), "List the last ten complete tickets, then explain how to schedule them."),
        ("code", code, "Review the Rust code above. Suggest three concrete improvements with tests."),
        ("reports", "".join(reports), "Summarize the main operational risks with five examples and recommendations."),
    ]


def make_request(binary, tokenizer, text, question, length, limit):
    # Truncate text using the engine tokenizer. The batch CLI supplies BOS.
    def token_count(prompt):
        raw = subprocess.check_output([binary, "--tokenizer", tokenizer], input=prompt.encode())
        return len(json.loads(raw.splitlines()[0].split(b": ", 1)[1])) + 1

    lo, hi = 0, len(text)
    while lo <= hi:
        mid = (lo + hi) // 2
        prompt = f"<｜User｜>{text[:mid]}\n\n{question}<｜Assistant｜></think>"
        n = token_count(prompt)
        if n == length:
            return {"prompt": prompt, "max_tokens": limit}
        if 0 < length - n <= 8:
            padded = prompt.replace("\n\n" + question, "\n\n" + question + " ." * (length - n))
            if token_count(padded) == length:
                return {"prompt": padded, "max_tokens": limit}
        if n < length:
            lo = mid + 1
        else:
            hi = mid - 1
    raise ValueError(f"cannot build {length}-token prompt")


def cases():
    inputs = corpus()
    yield "warmup", *inputs[2][1:], 512, 8
    for length, limit in [(4096, 256), (16384, 1)]:
        for name, text, question in inputs:
            yield name, text, question, length, limit


def summarize(rows):
    plan = list(cases())
    if len(rows) != len(plan):
        raise ValueError("incomplete run")
    for row, (name, _, _, length, limit) in zip(rows, plan):
        if (row["prompt_tokens"], row["output_limit"]) != (length, limit):
            raise ValueError(f"unexpected {name} length or output limit")
        if row["prefill_ns"] <= 0 or not 1 <= row["generated_tokens"] <= limit:
            raise ValueError(f"invalid {name} measurement")
        if length == 4096 and (row["generated_tokens"] < 2 or row["decode_ns"] <= 0):
            raise ValueError(f"no decode measurement for {name}")
    result = {}
    for n in (4096, 16384):
        group = [r for r in rows if r["prompt_tokens"] == n]
        result[f"pp{n//1024}k"] = n * len(group) * 1e9 / sum(r["prefill_ns"] for r in group)
        if n == 4096:
            result["decode_tokens"] = sum(r["generated_tokens"] - 1 for r in group)
            result["decode"] = result["decode_tokens"] * 1e9 / sum(r["decode_ns"] for r in group)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("tokenizer")
    parser.add_argument("options", nargs=argparse.REMAINDER, help="--config FILE --model FILE ...")
    args = parser.parse_args()
    requests = [make_request(args.binary, args.tokenizer, *case[1:]) for case in cases()]
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests).encode()
    print(json.dumps({"input_sha256": hashlib.sha256(payload).hexdigest()}), flush=True)
    cmd = [args.binary, *args.options, "--stream-json", args.tokenizer, "--max-tokens", "256", "--timing"]
    rows = []
    # Ignore all output text. Keep diagnostic counters only.
    # Feed a seekable file so the bounded batch queue cannot block stderr reads.
    with tempfile.TemporaryFile() as inputs:
        inputs.write(payload)
        inputs.seek(0)
        with subprocess.Popen(cmd, stdin=inputs, stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE) as proc:
            for line in proc.stderr:
                if not line.startswith(b"{"):
                    print(line.decode(errors="replace").rstrip(), file=sys.stderr)
                    continue
                event = json.loads(line)
                if event.get("event") == "summary":
                    data = event["data"]
                    row = {k: data[k] for k in ("prompt_tokens", "output_limit", "prefill_ns",
                           "decode_ns", "generated_tokens", "prefill_storage_read_bytes",
                           "decode_storage_read_bytes")}
                    rows.append(row)
                    print(json.dumps(row), flush=True)
            if proc.wait():
                raise SystemExit(proc.returncode)
    print(json.dumps(summarize(rows)))


if __name__ == "__main__":
    main()
