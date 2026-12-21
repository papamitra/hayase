"""Pack independent labeled prefill windows. Run after download.py."""

import argparse
import collections
import json
import random
import re

from download import DATA, GENERAL, SOURCES, STRATA, digest, inputs

LANG = {
    "python": ("py", "python", "python3"),
    "cpp": ("c", "cpp", "c++", "cuda", "cu"),
    "rust": ("rust", "rs"),
    "js": ("js", "ts", "javascript", "typescript", "jsx", "tsx"),
}


def coding_tag(messages):
    question = next(m["content"] for m in messages if m["role"] == "user")
    lang = "ja" if re.search("[ぁ-ゖァ-ヺ]", question) else "en"
    text = "\n".join(m["content"] for m in messages)
    tags = set(re.findall(r"```\s*([a-zA-Z0-9+]+)", text.lower()))
    matches = [k for k, aliases in LANG.items() if tags.intersection(aliases)]
    return "coding/" + lang + "/" + (matches[0] if len(matches) == 1 else "other")


def records(source, rng):
    import pyarrow as pa
    import pyarrow.parquet as pq

    files = list(inputs(source))
    if source == "roleplay":
        rows = [json.loads(line)["messages"] for line in files[0].open()]
    else:
        tables = [pq.read_table(path, columns=["messages"]) for path in files]
        rows = pa.concat_tables(tables)["messages"]
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    for index in indices:
        row = rows[index]
        yield row if isinstance(row, list) else row.as_py()


def general_records(source, rng):
    path = next(inputs(source))
    if source == "magpie":
        # Shuffle offsets instead of decoding hundreds of MB of unused records.
        with path.open("rb") as f:
            offsets = []
            while line := f.readline():
                offsets.append(f.tell() - len(line))
            rng.shuffle(offsets)
            for offset in offsets:
                f.seek(offset)
                yield json.loads(f.readline())["conversations"]
        return
    if source == "math":
        import pyarrow.parquet as pq

        rows = pq.read_table(path, columns=["question", "answer"]).to_pylist()
    elif source == "summary":
        with path.open() as f:
            rows = [r for r in map(json.loads, f) if r["category"] == "summarization"]
    else:
        raise ValueError(f"unknown source: {source}")
    rng.shuffle(rows)
    for row in rows:
        if source == "math":
            question, answer = row["question"], row["answer"]
        else:
            question = row["instruction"] + "\n\n" + row["context"]
            answer = row["response"]
        yield [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]


def strata_records():
    for path in inputs("strata"):
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                kind = row.get("kind", "questions")
                messages = row.get("messages")
                if messages is None:
                    messages = [{"role": "document", "content": row["text"]}]
                yield "strata/" + kind, messages


def prepare(dest, seed, tokens, window, strata=False, general=False):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(next(inputs("tokenizer"))))
    rng = random.Random(seed)
    dest.mkdir(parents=True, exist_ok=True)
    labels = {}
    batches = []
    sample_counts = collections.Counter()
    if strata:
        sources = {"tokenizer": SOURCES["tokenizer"], **STRATA}
        quotas = [("strata", None)]
    elif general:
        share = tokens * 2 // 7
        quotas = [("magpie", tokens - 2 * share), ("math", share), ("summary", share)]
        sources = {"tokenizer": SOURCES["tokenizer"], **GENERAL}
    else:
        coding, creative = tokens * 45 // 100, tokens * 30 // 100
        quotas = [
            ("coding", coding),
            ("creative", creative),
            ("roleplay", tokens - coding - creative),
        ]
        sources = SOURCES
    for domain, quota in quotas:
        ids, groups = [], []
        if strata:
            rows = strata_records()
        elif general:
            rows = ((domain, m) for m in general_records(domain, rng))
        else:
            rows = (
                (coding_tag(m) if domain == "coding" else domain, m)
                for m in records(domain, rng)
            )
        for tag, messages in rows:
            sample_counts[domain] += 1
            for m in messages:
                role = m["role"]
                label = tag + ("/answer" if role == "assistant" else "/prompt")
                group = labels.setdefault(label, len(labels))
                prefix = {
                    "user": [128803],
                    "assistant": [128804, 128822],
                    "system": [128799],
                    "document": [],
                }[role]
                part = prefix + tok.encode(m["content"], add_special_tokens=False).ids
                if role in ("assistant", "document"):
                    part.append(1)
                ids.extend(part)
                groups.extend([group] * len(part))
            if quota is not None and len(ids) >= quota:
                break
        if quota is None:
            # The public Strata files are included in full, with a BOS per window.
            quota = len(ids) + (len(ids) + window - 2) // (window - 1)
        if len(ids) < quota and domain != "strata":
            raise ValueError(f"insufficient data for {domain}")
        # Each window gets one BOS. Split evenly so there is no tiny tail.
        n = (quota + window - 1) // window
        offset = 0
        for i in range(n):
            length = (i + 1) * quota // n - i * quota // n
            end = offset + length - 1
            batches.append(
                {
                    "ids": [0] + ids[offset:end],
                    "groups": [groups[offset]] + groups[offset:end],
                }
            )
            offset = end
        if domain == "strata" and offset != len(ids):
            raise ValueError("incomplete Strata corpus")
    rng.shuffle(batches)
    path = dest / "batch.jsonl"
    with path.open("w") as out:
        for batch in batches:
            print(json.dumps(batch, separators=(",", ":")), file=out)
    counts = collections.Counter(i for b in batches for i in b["groups"])
    meta = {
        "seed": seed,
        "tokens": sum(counts.values()),
        "window": window,
        "samples": sample_counts,
        "sources": sources,
        "sha256": digest(path),
        "labels": {i: key for key, i in labels.items() if counts[i]},
        "group_tokens": counts,
        "windows": len(batches),
    }
    (dest / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        {
            "samples": sample_counts,
            "windows": len(batches),
            "tokens": sum(counts.values()),
            "groups": len(counts),
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1214)
    p.add_argument("--tokens", type=int, default=300000)
    p.add_argument("--window", type=int, default=15000)
    corpus = p.add_mutually_exclusive_group()
    corpus.add_argument(
        "--general", action="store_true", help="Japanese QA, math and summaries"
    )
    corpus.add_argument(
        "--strata",
        action="store_true",
        help="all public Strata-DS documents and prompts only",
    )
    args = p.parse_args()
    if args.tokens < 40 or args.window < 4:
        p.error("need at least 40 tokens and windows of at least 4")
    if args.strata and args.tokens != 300000:
        p.error("--strata has a fixed source mix, omit --tokens")
    name = f"{args.seed}-{args.tokens}-{args.window}"
    if args.strata:
        name = f"strata-{args.seed}-{args.window}"
    elif args.general:
        name = "general-" + name
    prepare(
        DATA / name,
        args.seed,
        args.tokens,
        args.window,
        strata=args.strata,
        general=args.general,
    )
