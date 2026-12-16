"""Build deterministic, single-stream Flash 1214 ID batches. Python 3.11+."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess


TASKS = {
    "python": ("Review these Python functions. Write a detailed bug report with tests.",
               "Design a shared Python validation module for this code and implement it.",
               "Write a pytest suite for the last five functions, including edge cases."),
    "rust": ("Review the Rust snippets for integer and bounds errors. Give patches.",
             "Design a reusable Rust library replacing these functions. Include examples.",
             "Write Rust property tests and regression tests for the last five functions."),
    "english": ("Write a detailed capacity plan with concrete examples from these records.",
                "Draft an incident review covering the final ten observations and risks.",
                "Compare the sites. Propose a monitoring strategy and escalation procedure."),
    "japanese": ("次の運用記録から、具体例を挙げて改善計画を日本語で詳しく書いてください。",
                 "記録の最後の十件を比較し、優先的に調査する内容と理由を論じてください。",
                 "担当者向けの監視項目と障害対応手順を、事例を交えて詳しくまとめてください。"),
    "dialogue": ("これまでの相談を振り返り、来週の旅行計画を日ごとに詳しく提案して。",
                 "直近の旅行相談を比べて、目的別の持ち物リストと注意事項をまとめて。",
                 "ここまでの相談内容を踏まえて、雨の日の代替案を具体的に十個考えて。"),
    "reasoning": ("Choose five feasible shipments from the last ten. Show the calculations.",
                  "Derive the minimum trips for each of the final ten loads. Justify each answer.",
                  "Build a scheduling algorithm for the loads and work through three examples."),
}


def records(kind, seed, rows):
    r = random.Random(seed)
    for i in range(rows):
        a, b, c, d = (r.randrange(1, 1000) for _ in range(4))
        city = r.choice("大阪 東京 札幌 仙台 京都 金沢 松山 福岡 松本 広島 盛岡 神戸".split())
        if kind in ("python", "rust"):
            op = r.choice(["+", "-", "*", "%"])
            name = r.choice(["limit", "offset", "weight", "adjust", "scale", "score"])
            if kind == "python":
                yield (f"def {name}_{i}(values, factor={a}):\n"
                       f"    return [x {op} factor + {b} for x in values if x % {c} < {d}]\n\n")
            else:
                yield (f"fn {name}_{i}(x: usize, a: &[usize]) -> usize {{\n"
                       f"    if x < {b} {{ a[x % {d}] {op} {a} }} else {{ x + {c} }}\n}}\n")
        elif kind == "english":
            site = r.choice("London Milan Seattle Madrid Lisbon Osaka Taipei Berlin".split())
            job = r.choice("restore backup replication audit migration compaction".split())
            yield (f"At {site}, run {i} of {job} moved {a} GB in {b} seconds. "
                   f"The queue grew from {c} to {d} items.\n")
        elif kind == "japanese":
            job = r.choice("保守 復元 点検 検索 移行 集計 更新".split())
            yield f"第{i}回、{city}の{job}作業は{a}件を{b}秒で処理。待機件数は{c}件から{d}件に変化。\n"
        elif kind == "dialogue":
            activity = r.choice("散歩 食事 買い物 釣り 観光 写真撮影 温泉巡り".split())
            yield (f"相談者：{city}で{activity}を楽しみたい。予算は{a*100}円です。\n"
                   f"案内人：{b%12+7}時に集合して、駅から{c}メートル先で{d%90+30}分ほど過ごしましょう。\n")
        else:
            yield (f"Load {i}: {a} boxes weighing {b} kg each. Truck capacity {c*10} kg, "
                   f"at most {d%20+1} trips. Boxes cannot be split.\n")


def encode(binary, tokenizer, text):
    data = subprocess.check_output([binary, "--tokenizer", tokenizer], input=text.encode())
    return json.loads(data.splitlines()[0].split(b": ", 1)[1])


def prepare(binary, tokenizer, directory):
    directory.mkdir(parents=True, exist_ok=True)
    batches = {}
    for n in [4096, 32768]:
        for j, (kind, tasks) in enumerate(TASKS.items()):
            for k, task in enumerate(tasks):
                seed = n + j * 100 + k
                body = encode(binary, tokenizer, "".join(records(kind, seed, n // 22)))
                end = encode(binary, tokenizer, f"\n\n{task}\n<｜Assistant｜></think>")
                # Batch mode supplies BOS. Keep the user marker, task and assistant boundary intact.
                ids = [128803] + body[:n - 2 - len(end)] + end
                assert len(ids) == n - 1 and ids[-2:] == [128804, 128822]
                batches[f"{kind}-{k}-{n}"] = ids
    warm = encode(binary, tokenizer, "<｜User｜>" + "".join(
        f"Item {i} costs {17*i+9} credits.\n" for i in range(90)))[:500]
    warm += encode(binary, tokenizer, "\nExplain the pattern.<｜Assistant｜></think>")
    for trial in range(3):
        names = list(batches)
        random.Random(1214 + trial).shuffle(names)
        payload = "".join(json.dumps(ids, separators=(",", ":")) + "\n"
                          for ids in [warm] + [batches[name] for name in names])
        (directory / f"{trial}.ids").write_text(payload)
        (directory / f"{trial}.json").write_text(json.dumps(["warmup"] + names))
        print(trial, hashlib.sha256(payload.encode()).hexdigest(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("tokenizer")
    parser.add_argument("directory", type=Path)
    prepare(**vars(parser.parse_args()))
