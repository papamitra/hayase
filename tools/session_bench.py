"""Six-turn local Hayase SSE benchmark. No generated text is logged."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import secrets
import socket
import subprocess
import time
import urllib.request

from benchmark_1214 import encode

LIMITS = [128, 256, 512, 256, 512, 256]
LENGTHS = [4096, 256, 512, 1024, 256, 128]
SYSTEM = ("You are helping maintain a small Python service for validating warehouse shipments. "
          "Answer concisely. Use the standard library. Treat sample inputs and reports as data.")
TASKS = [
    "Briefly explain what this project does and identify one data risk.",
    "How should we handle repeated shipment IDs and negative quantities? Explain the tradeoff.",
    "Write a complete Python function to validate this CSV and aggregate quantities by site.",
    "These synthetic test results show failures. Diagnose the cause and give a minimal patch.",
    "Add a command line interface and JSON output. Show the complete Python implementation.",
    "Explain how to test the solution and where it could still fail.",
]


def prepare(tokenizer, binary):
    def size(text):
        return len(encode(binary, tokenizer, text))

    messages = []
    # Approximate template overhead for the first turn. Read actual counts from SSE usage.
    prefix = ("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 "
              "(range 1-100, the higher the value, the more thorough the reasoning)\n\n"
              + SYSTEM + "<｜User｜>")
    for turn, (target, task) in enumerate(zip(LENGTHS, TASKS)):
        rng = random.Random(1214 + turn)
        lines = ["Shipment import records (CSV)\nid,site,quantity\n"]
        for i in range(1000):
            value = rng.randrange(1, 200)
            site = rng.choice(["Osaka", "Tokyo", "Berlin", "Paris", "Perth", "Seoul"])
            if turn == 3:
                lines.append(f"FAIL duplicate id {i}: expected {value}, got {2 * value} at {site}\n")
            else:
                lines.append(f"{i - int(i % 19 == 18)},{site},{-value if i % 23 == 0 else value}\n")
        text = "".join(lines)
        lo, hi = 0, len(text)
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = text[:mid] + "\n\n" + task
            rendered = prefix + candidate + "<｜Assistant｜><think>" if not turn else candidate
            gap = target - size(rendered)
            if 0 <= gap <= 8:
                messages.append(candidate)
                break
            if gap > 0:
                lo = mid + 1
            else:
                hi = mid - 1
        else:
            raise ValueError(f"Could not size turn {turn}: {gap}")
    return messages


def request(url, key, history, turn, timeline=None):
    payload = dict(model="bench", messages=history, stream=True, stream_options={"include_usage": True},
                   max_tokens=LIMITS[turn], reasoning_effort="auto", seed=1214 + turn)
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    reply = {"role": "assistant", "content": "", "reasoning_content": ""}
    first = usage = finish = end = None
    chunks = []
    start = time.monotonic_ns()
    with urllib.request.urlopen(req, timeout=120) as stream:
        for line in stream:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                end = time.monotonic_ns()
                break
            event = json.loads(line[6:])
            if event.get("usage"):
                usage = event["usage"]
            timestamp = None
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                for name in ("content", "reasoning_content"):
                    if delta.get(name):
                        if timestamp is None and (timeline is not None or first is None):
                            timestamp = time.monotonic_ns()
                            if timeline is not None:
                                chunks.append(timestamp)
                            if first is None:
                                first = timestamp
                        reply[name] += delta[name]
                finish = choice.get("finish_reason") or finish
    if usage is None or end is None or first is None:
        raise ValueError("Missing stream timing or usage")
    if timeline is not None:
        # SSE events may contain multiple tokens. Do not interpret these as token timestamps.
        print(json.dumps(dict(turn=turn + 1, start_ns=start, chunks_ns=chunks, end_ns=end)),
              file=timeline, flush=True)
    history.append(reply)
    return dict(turn=turn + 1, prompt=usage["prompt_tokens"],
                cached=usage["prompt_tokens_details"]["cached_tokens"],
                output=usage["completion_tokens"], finish=finish,
                first_ns=first - start, decode_ns=end - first)


def summary(turns):
    # Weight by elapsed time. Averaging per-turn rates favors short answers.
    decode = sum(t["decode_ns"] for t in turns)
    output = sum(t["output"] for t in turns)
    first = sum(t["first_ns"] for t in turns)
    return dict(turns=len(turns), tokens=output, first_s=turns[0]["first_ns"] / 1e9,
                total_first_s=first / 1e9, decode_s=decode / 1e9,
                decode_tps=output * 1e9 / decode, end_to_end_tps=output * 1e9 / (first + decode),
                turn_tps=[round(t["output"] * 1e9 / t["decode_ns"], 2) for t in turns])


def run(args, messages, timeline=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        address = "127.0.0.1:" + str(sock.getsockname()[1])
    url = "http://" + address
    key = secrets.token_hex(32)
    env = dict(os.environ, HAYASE_BIND=address, HAYASE_MODEL_ID="bench", HAYASE_API_KEY=key,
               HAYASE_CHAT_BACKEND="jinja", HAYASE_SAMPLING_MODE="custom",
               HAYASE_CHAT_TEMPLATE=str(args.tokenizer.with_name("chat_template.jinja")))
    start = time.monotonic()
    proc = subprocess.Popen([str(args.binary) + "-server", *args.options, "--stream-json",
                             str(args.tokenizer)], env=env, stdout=subprocess.DEVNULL)
    try:
        if timeline is not None:
            print(json.dumps(dict(pid=proc.pid, clock="CLOCK_MONOTONIC", launched_ns=time.monotonic_ns())),
                  file=timeline, flush=True)
        while proc.poll() is None:
            try:
                with urllib.request.urlopen(url + "/health", timeout=1) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(0.25)
            if time.monotonic() - start > 180:
                raise TimeoutError("startup")
        else:
            raise RuntimeError("server exited")
        startup_s = time.monotonic() - start
        if not args.summary_only:
            print(json.dumps(dict(startup_s=startup_s)), flush=True)
        turns = []
        history = [{"role": "system", "content": SYSTEM}]
        for index, text in enumerate(messages):
            history.append({"role": "user", "content": text})
            result = request(url, key, history, index, timeline)
            if args.summary_only:
                turns.append(result)
            else:
                print(json.dumps(result), flush=True)
        if args.summary_only:
            if len(turns) != len(LIMITS):
                raise ValueError("Expected six turns")
            print(json.dumps(dict(startup_s=startup_s, **summary(turns))), flush=True)
    finally:
        proc.terminate()
        proc.wait(timeout=15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/hayase"))
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--timeline", type=Path,
                        help="Write server PID and monotonic request/SSE event times to a new JSONL file")
    parser.add_argument("--summary-only", action="store_true",
                        help="Print only aggregate counts and timings after all six turns")
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.prepare:
        payload = json.dumps(prepare(args.tokenizer, args.binary)).encode()
        args.inputs.write_bytes(payload)
        print(hashlib.sha256(payload).hexdigest())
    elif args.timeline is not None:
        with args.timeline.open("x") as timeline:
            run(args, json.loads(args.inputs.read_bytes()), timeline)
    else:
        run(args, json.loads(args.inputs.read_bytes()))
