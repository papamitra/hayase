"""Run with python -m unittest from tools/expert-profile."""

import json
import random
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import generate
from compare import compare, ranking
from convert import E, K, L, cold_map, export, merge, select, strp, validate
from prepare import coding_tag, general_records


def group(tokens):
    row = [
        {
            "ranks": [tokens if e == i else 0 for i in range(K)],
            "share": tokens / K if e < K else 0,
        }
        for e in range(E)
    ]
    return {"tokens": tokens, "layers": [row] * L}


def fixture():
    return {
        "version": 1,
        "num_layers": L,
        "num_experts": E,
        "top_k": K,
        "groups": {
            "coding/ja/python/prompt": group(3),
            "coding/ja/python/answer": group(5),
            "creative/answer": group(17),
        },
    }


class ProfileTest(unittest.TestCase):
    def test_cold_map_threshold(self):
        data = fixture()
        data["groups"] = {"a/prompt": group(200), "b/answer": group(800)}
        # Move one selection to expert 6 in layer zero only.
        a = data["groups"]["a/prompt"]
        row = [dict(entry, ranks=entry["ranks"][:]) for entry in a["layers"][0]]
        a["layers"][0] = row
        row[0]["ranks"][0] -= 1
        row[6]["ranks"][0] += 1
        self.assertIn(6, cold_map(data, 0.25)[0])  # pooled: 1/1000
        self.assertIn(6, cold_map(data, 0.25, ["a,b"])[0])
        equal = cold_map(data, 0.25, ["a", "b"])
        self.assertNotIn(6, equal[0])  # equal: exactly 0.25%
        self.assertIn(6, equal[1])
        for groups in (["a", "a"], ["missing"]):
            with self.assertRaises(ValueError):
                cold_map(data, 0.25, groups)

    def test_counts_and_conservation(self):
        master = fixture()
        for part in master["groups"].values():
            validate(part)
        n, row = select(master)
        self.assertEqual((n, sum(row[0])), (25, 25 * K))
        self.assertEqual(select(master, "coding")[0], 8)
        self.assertEqual(select(master, "coding/ja", "answer")[0], 5)
        with self.assertRaises(ValueError):
            select(master, "coding/en")
        part = group(1)
        part["layers"][0][0]["ranks"][0] = 0
        with self.assertRaises(ValueError):
            validate(part)

    def test_strp_roundtrip(self):
        _, rows = select(fixture())
        rows[2][300] = 100
        data = strp(rows)
        self.assertEqual(
            struct.unpack_from("<4s5I", data), (b"STRP", 1, L, E, L * E, L * E)
        )
        order = list(struct.iter_unpack("<HH", data[24 : 24 + 4 * L * E]))
        self.assertEqual(order[0], (2, 300))
        self.assertEqual(order[-2:], [(L - 2, E - 1), (L - 1, E - 1)])
        inverse = struct.unpack(f"<{L * E}I", data[24 + 4 * L * E :])
        for idx, (layer, expert) in enumerate(order):
            self.assertEqual(inverse[layer * E + expert], idx)

    def test_recipe_selects_full_prefill_and_matching_quantization(self):
        for recipe, cfg, quant, fmt in (
            ([], "r9700-quality.toml", "UD-IQ2_XXS", "strp"),
            (["--recipe", "gb10-iq1-s"], "gb10-quality.toml", "UD-IQ1_S", "strp-share"),
        ):
            with self.subTest(cfg=cfg), TemporaryDirectory() as tmp:
                path = Path(tmp)
                batch = path / "batch.jsonl"
                batch.touch()
                manifest = {"sha256": generate.digest(batch), "window": 15000}
                (path / "manifest.json").write_text(json.dumps(manifest))
                argv = ["generate.py", tmp, "--hayase", "app", "--model", "weights", *recipe]
                with (
                    patch("sys.argv", argv),
                    patch("generate.subprocess.run") as run,
                    patch("generate.pack", return_value={}) as pack,
                    patch("generate.export") as export_mock,
                ):
                    generate.main()
                cmd = run.call_args.args[0]
                self.assertEqual(cmd[cmd.index("--config") + 1].name, cfg)
                self.assertIn("builtin:strata-ds", cmd)
                self.assertNotIn("--resident-experts-only", cmd)
                self.assertEqual("--k-tensor-prefill" in cmd, bool(recipe))
                self.assertEqual("--wmma-experts" in cmd, not recipe)
                pack.assert_called_once_with(path.resolve(), "DeepSeek-V4.1-Flash-1214", quant)
                self.assertEqual(export_mock.call_args.args[2], fmt)

    def test_iq1s_steps_cover_only_supported_reductions(self):
        from convert import iq1s_steps

        scores = [[float(i + 1) for i in range(E)] for _ in range(L)]
        scores[20][0] = 0.0
        data = iq1s_steps(scores)
        self.assertEqual(len(data), 50_688)
        self.assertEqual(struct.unpack_from("<H", data)[0], 20 * E)
        levels = [8] * (L * E)
        for (item,) in struct.iter_unpack("<H", data):
            index = item & 0x7FFF
            keep = 1 + (item >> 15)
            self.assertLess(keep, levels[index])
            self.assertLess(index, L * E)
            levels[index] = keep
        self.assertTrue(all(n == 1 for n in levels))

    def test_router_share_ranking_only_changes_the_selected_export(self):
        src = fixture()
        # Equal hits. Only change layer 0 of the selected answer group.
        g = src["groups"]["coding/ja/python/answer"]
        row = [entry.copy() for entry in g["layers"][0]]
        row[0]["share"] -= 0.25
        row[3]["share"] += 0.25
        g["layers"][0] = row
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "ranking.bin"
            export(src, path, "strp-share", "coding", "answer")
            self.assertEqual(ranking(path)[0], (0, 3))
            export(src, path, "strp-share", "coding", "prompt")
            self.assertEqual(ranking(path)[0], (0, 0))
            export(src, path, "strp", "coding", "answer")
            self.assertEqual(ranking(path)[0], (0, 0))
            row[3]["share"] = float("nan")
            with self.assertRaises(ValueError):
                export(src, path, "strp-share", "coding", "answer")

    def test_exports(self):
        with TemporaryDirectory() as tmp:
            for fmt in ("csv", "counts", "cold64", "strp"):
                path = Path(tmp) / fmt
                export(fixture(), path, fmt, "all", "both")
                self.assertGreater(path.stat().st_size, 0)
            self.assertEqual(len((Path(tmp) / "counts").read_text().splitlines()), L)

    def test_comparison(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.bin"
            path.write_bytes(strp(select(fixture())[1]))
            order = ranking(path)
            (result,) = compare(fixture(), order, order[::-1], [K * L], "all", "both")
            self.assertEqual(result["common"], 0)
            self.assertEqual(result["left_pct"], 100)
            self.assertEqual(result["right_pct"], 0)
            broken = bytearray(path.read_bytes())
            broken[24:28] = broken[28:32]
            path.write_bytes(broken)
            with self.assertRaises(ValueError):
                ranking(path)

    def test_merge_weights_by_token_and_rejects_overlap(self):
        base = fixture()
        base.update(
            model="test", quantization="test", measure="prefill", recipe={"tokens": 25}
        )
        extra = {
            **base,
            "recipe": {"tokens": 11},
            "groups": {"strata/chat/prompt": group(11)},
        }
        combined = merge(base, extra)
        self.assertEqual(combined["recipe"]["tokens"], 36)
        self.assertEqual(select(combined)[1][0][0], 36)
        self.assertEqual(select(combined, "strata")[0], 11)
        with self.assertRaises(ValueError):
            merge(base, base)
        with self.assertRaises(ValueError):
            merge(base, {**extra, "quantization": "other"})

    def test_general_messages(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.jsonl"

            def read(source, rows):
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))
                with patch("prepare.inputs", return_value=iter([path])):
                    return list(general_records(source, random.Random(1214)))

            summary = dict(
                category="summarization", instruction="要約", context="文", response="答"
            )
            (pair,) = read("summary", [dict(category="open_qa"), summary])
            self.assertEqual(
                pair,
                [
                    {"role": "user", "content": "要約\n\n文"},
                    {"role": "assistant", "content": "答"},
                ],
            )
            records = [{"conversations": pair}, {"conversations": pair[:1]}]
            self.assertCountEqual(read("magpie", records), [pair, pair[:1]])

    def test_tags(self):
        def tag(user, answer):
            return coding_tag(
                [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": answer},
                ]
            )

        self.assertEqual(tag("例を示して", "\x60\x60\x60py\n"), "coding/ja/python")
        self.assertEqual(tag("write code", "\x60\x60\x60c++\n"), "coding/en/cpp")
        self.assertEqual(tag("question", "no code"), "coding/en/other")
