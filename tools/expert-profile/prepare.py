"""Pack independent labeled prefill windows. Run after download.py."""

import argparse
import collections
import json
import random
import re

from download import DATA, SOURCES, digest, inputs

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


def prepare(dest, seed, tokens, window):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(next(inputs("tokenizer"))))
    rng = random.Random(seed)
    dest.mkdir(parents=True, exist_ok=True)
    labels = {}
    batches = []
    sample_counts = collections.Counter()
    for domain, quota in zip(
        ("coding", "creative", "roleplay"),
        (
            tokens * 45 // 100,
            tokens * 30 // 100,
            tokens - tokens * 45 // 100 - tokens * 30 // 100,
        ),
    ):
        ids, groups = [], []
        for messages in records(domain, rng):
            tag = coding_tag(messages) if domain == "coding" else domain
            sample_counts[domain] += 1
            for m in messages:
                role = m["role"]
                label = tag + ("/answer" if role == "assistant" else "/prompt")
                group = labels.setdefault(label, len(labels))
                prefix = {
                    "user": [128803],
                    "assistant": [128804, 128822],
                    "system": [128799],
                }[role]
                part = prefix + tok.encode(m["content"], add_special_tokens=False).ids
                if role == "assistant":
                    part.append(1)
                ids.extend(part)
                groups.extend([group] * len(part))
            if len(ids) >= quota:
                break
        if len(ids) < quota:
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
    rng.shuffle(batches)
    path = dest / "batch.jsonl"
    with path.open("w") as out:
        for batch in batches:
            print(json.dumps(batch, separators=(",", ":")), file=out)
    counts = collections.Counter(i for b in batches for i in b["groups"])
    meta = {
        "seed": seed,
        "tokens": tokens,
        "window": window,
        "samples": sample_counts,
        "sources": SOURCES,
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
    args = p.parse_args()
    if args.tokens < 40 or args.window < 4:
        p.error("need at least 40 tokens and windows of at least 4")
    prepare(
        DATA / f"{args.seed}-{args.tokens}-{args.window}",
        args.seed,
        args.tokens,
        args.window,
    )
