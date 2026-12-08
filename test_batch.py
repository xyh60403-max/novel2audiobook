#!/usr/bin/env python3
"""tools/batch_run.py 的单元测试（不调 API、不渲染）。"""

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools"))

import batch_run  # noqa: E402


def _args(cast_path, *, auto_cast=False, base_cast=None):
    return SimpleNamespace(cast=cast_path, auto_cast=auto_cast, base_cast=base_cast)


def _valid_cast() -> dict:
    return {
        "narrator": {"voice": "sid:50", "speed": 1.0},
        "characters": {"甲": {"voice": "sid:8"}},
    }


class TestBatchHelpers(unittest.TestCase):
    def test_chapter_id_from_filename(self):
        self.assertEqual(batch_run.chapter_id(Path("web_ep07_第一章6「起始的结束」.txt")), "ep07")
        self.assertEqual(batch_run.chapter_id(Path("weird.txt")), "weird")

    def test_parse_attr_output(self):
        text = (
            "[完成] 目标 76 条 / 25 批，实际改动 63 条\n"
            "[覆盖率] 说话人已知比例 = 85.0%（人工记录 0 条已跳过）\n"
            "[usage] 调用 29 次｜输入 41565 tokens｜输出 5235 tokens｜耗时 39.7s\n"
        )
        m = batch_run.parse_attr_output(text)
        self.assertEqual(m["coverage"], 85.0)
        self.assertEqual(m["calls"], 29)
        self.assertEqual(m["tokens_in"], 41565)
        self.assertEqual(m["tokens_out"], 5235)
        self.assertEqual(m["llm_seconds"], 39.7)

    def test_parse_attr_output_missing_fields(self):
        self.assertEqual(batch_run.parse_attr_output("没有指标"), {})

    def test_max_continuation_counting(self):
        recs = [
            {"id": "a", "continuation": True},
            {"id": "b", "continuation": True},
            {"id": "c"},
            {"id": "d", "continuation": True},
            {"id": "e", "continuation": True},
            {"id": "f", "continuation": True},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.jsonl"
            path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs), encoding="utf-8")
            self.assertEqual(batch_run.max_continuation(path), 3)

    def test_done_marker_skips_chapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "ep01.done").write_text("{}", encoding="utf-8")
            args = type("A", (), {"out_dir": out, "force": False})()
            r = batch_run.process_one(args, Path("web_ep01_x.txt"))
            self.assertTrue(r["skipped"])


class TestAutoCast(unittest.TestCase):
    """Step 3 · C1：--auto-cast / --base-cast，建角必须在线程池之前串行完成。"""

    def _builder(self, calls, *, fail=False):
        def build(chapters, base_cast, out_path):
            calls.append({"chapters": [Path(c).name for c in chapters],
                          "base_cast": base_cast, "out": Path(out_path)})
            if fail:
                raise RuntimeError("模拟 LLM 不可用")
            draft = _valid_cast()
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            Path(out_path).write_text(json.dumps(draft, ensure_ascii=False), encoding="utf-8")
            return draft
        return build

    def test_cast_usable_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good.json"
            good.write_text(json.dumps(_valid_cast(), ensure_ascii=False), encoding="utf-8")
            no_narr = Path(tmp) / "no_narr.json"
            no_narr.write_text(json.dumps({"characters": {}}, ensure_ascii=False), encoding="utf-8")
            bad = Path(tmp) / "bad.json"
            bad.write_text("{不是 json", encoding="utf-8")
            self.assertTrue(batch_run.cast_is_usable(good))
            self.assertFalse(batch_run.cast_is_usable(no_narr))
            self.assertFalse(batch_run.cast_is_usable(bad))
            self.assertFalse(batch_run.cast_is_usable(Path(tmp) / "missing.json"))
            self.assertFalse(batch_run.cast_is_usable(None))

    def test_existing_cast_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            cast = Path(tmp) / "arc1.json"
            cast.write_text(json.dumps(_valid_cast(), ensure_ascii=False), encoding="utf-8")
            before = cast.read_text(encoding="utf-8")
            calls = []
            logs = []
            res = batch_run.prepare_cast(
                _args(cast, auto_cast=True), [Path("web_ep01_x.txt")],
                builder=self._builder(calls), log=logs.append,
            )
            self.assertFalse(res["built"])
            self.assertEqual(res["reason"], "exists")
            self.assertEqual(calls, [])
            self.assertEqual(cast.read_text(encoding="utf-8"), before)
            self.assertTrue(any("永不覆盖" in line or "跳过自动建角" in line for line in logs))

    def test_missing_cast_without_auto_cast_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            cast = Path(tmp) / "arc2.json"
            res = batch_run.prepare_cast(_args(cast), [Path("web_ep01_x.txt")])
            self.assertIn("error", res)
            self.assertIn("--auto-cast", res["error"])
            self.assertFalse(cast.exists())

    def test_missing_cast_autocast_builds_draft_atomically(self):
        with tempfile.TemporaryDirectory() as tmp:
            cast = Path(tmp) / "cast" / "arc2.json"
            calls = []
            res = batch_run.prepare_cast(
                _args(cast, auto_cast=True),
                [Path("web_ep01_a.txt"), Path("web_ep02_b.txt")],
                builder=self._builder(calls),
            )
            self.assertTrue(res["built"])
            self.assertEqual(res["reason"], "missing")
            self.assertEqual(res["characters"], 1)
            self.assertTrue(cast.exists())
            self.assertTrue(batch_run.cast_is_usable(cast))
            # 没有残留 .tmp 半截文件
            self.assertEqual(list(cast.parent.glob("*.tmp")), [])
            self.assertEqual(calls[0]["chapters"], ["web_ep01_a.txt", "web_ep02_b.txt"])

    def test_invalid_cast_is_rebuilt_with_autocast(self):
        with tempfile.TemporaryDirectory() as tmp:
            cast = Path(tmp) / "arc2.json"
            cast.write_text("{坏的", encoding="utf-8")
            calls = []
            res = batch_run.prepare_cast(
                _args(cast, auto_cast=True), [Path("web_ep01_a.txt")],
                builder=self._builder(calls),
            )
            self.assertTrue(res["built"])
            self.assertEqual(res["reason"], "invalid")
            self.assertTrue(batch_run.cast_is_usable(cast))

    def test_base_cast_is_inherited_and_missing_base_warns(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "arc1.json"
            base.write_text(json.dumps(_valid_cast(), ensure_ascii=False), encoding="utf-8")
            cast = Path(tmp) / "arc2.json"
            calls = []
            res = batch_run.prepare_cast(
                _args(cast, auto_cast=True, base_cast=base), [Path("web_ep01_a.txt")],
                builder=self._builder(calls),
            )
            self.assertTrue(res["built"])
            self.assertEqual(calls[0]["base_cast"], base)

            logs = []
            cast2 = Path(tmp) / "arc3.json"
            calls2 = []
            res2 = batch_run.prepare_cast(
                _args(cast2, auto_cast=True, base_cast=Path(tmp) / "nope.json"),
                [Path("web_ep01_a.txt")],
                builder=self._builder(calls2), log=logs.append,
            )
            self.assertTrue(res2["built"])
            self.assertIsNone(calls2[0]["base_cast"])
            self.assertTrue(any("--base-cast 不存在" in line for line in logs))

    def test_builder_failure_leaves_no_cast_and_reports_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            cast = Path(tmp) / "arc2.json"
            calls = []
            res = batch_run.prepare_cast(
                _args(cast, auto_cast=True), [Path("web_ep01_a.txt")],
                builder=self._builder(calls, fail=True),
            )
            self.assertFalse(res["built"])
            self.assertEqual(res["reason"], "error")
            self.assertIn("模拟 LLM 不可用", res["error"])
            self.assertFalse(cast.exists())

    def test_auto_cast_runs_before_workers(self):
        """关键顺序：prepare_cast 必须先于 ThreadPoolExecutor 执行。"""
        order: list[str] = []
        seen_args = {}

        def fake_prepare(args, files):
            order.append("cast")
            seen_args["auto_cast"] = args.auto_cast
            seen_args["base_cast"] = args.base_cast
            seen_args["cast"] = args.cast
            return {"built": True, "reason": "missing", "path": str(args.cast), "characters": 1}

        def fake_process(args, txt):
            order.append("worker")
            return {"chapter": batch_run.chapter_id(txt), "skipped": False, "coverage": 80.0}

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            src.mkdir()
            (src / "web_ep01_a.txt").write_text("第一章", encoding="utf-8")
            (src / "web_ep02_b.txt").write_text("第二章", encoding="utf-8")
            out = Path(tmp) / "out"
            orig_prepare, orig_process = batch_run.prepare_cast, batch_run.process_one
            batch_run.prepare_cast, batch_run.process_one = fake_prepare, fake_process
            try:
                code = batch_run.main(
                    [
                        "--dir", str(src), "--out-dir", str(out),
                        "--cast", str(Path(tmp) / "cast" / "arc2.json"),
                        "--auto-cast", "--base-cast", str(Path(tmp) / "arc1.json"),
                        "--workers", "2", "--limit", "2",
                    ]
                )
            finally:
                batch_run.prepare_cast, batch_run.process_one = orig_prepare, orig_process

            self.assertEqual(code, 0)
            self.assertEqual(order[0], "cast", order)
            self.assertEqual(order.count("worker"), 2)
            self.assertTrue(seen_args["auto_cast"])
            self.assertEqual(seen_args["base_cast"], Path(tmp) / "arc1.json")
            self.assertTrue((out / "_summary.md").exists())


class TestFileDiscovery(unittest.TestCase):
    """通用化：batch_run 不应只认文件名含 `_ep` 的输入。"""

    def test_vol3_naming_is_accepted(self):
        seen: list[str] = []

        def fake_prepare(args, files):
            return {"built": False, "reason": "ok"}

        def fake_process(args, txt):
            seen.append(batch_run.chapter_id(txt))
            return {"chapter": batch_run.chapter_id(txt), "skipped": False, "coverage": 90.0}

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            src.mkdir()
            (src / "vol3_ch02.txt").write_text("章", encoding="utf-8")
            (src / "vol3_rest1.txt").write_text("章", encoding="utf-8")
            out = Path(tmp) / "out"
            orig = batch_run.prepare_cast, batch_run.process_one
            batch_run.prepare_cast, batch_run.process_one = fake_prepare, fake_process
            try:
                code = batch_run.main(
                    [
                        "--dir", str(src), "--pattern", "vol3_*.txt",
                        "--only", "vol3_ch02,vol3_rest1",
                        "--out-dir", str(out), "--cast", str(Path(tmp) / "c.json"),
                        "--workers", "1",
                    ]
                )
            finally:
                batch_run.prepare_cast, batch_run.process_one = orig

        self.assertEqual(code, 0)
        self.assertEqual(sorted(seen), ["vol3_ch02", "vol3_rest1"])


class TestPostcheck(unittest.TestCase):
    def test_postcheck_small_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = Path(tmp) / "rest1_ds.jsonl"
            rows = [
                {"id": f"p{i}", "type": "dialogue", "speaker": "unknown" if i < 2 else "甲"}
                for i in range(6)
            ]
            ds.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )
            cast = Path(tmp) / "cast.json"
            cast.write_text(
                json.dumps({"characters": {"甲": {"voice": "zh-CN-YunxiNeural"}}}, ensure_ascii=False),
                encoding="utf-8",
            )
            result = batch_run.postcheck(ds, cast)
        self.assertEqual(result["gate"], "SMALL_SAMPLE")
        self.assertEqual(result["gate_dialogue"], 6)
        self.assertEqual(result["gate_unknown"], 2)
        self.assertIn("lint_issues", result)

    def test_summary_contains_lint_and_small_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            src.mkdir()
            (src / "vol3_rest1.txt").write_text("章", encoding="utf-8")
            out = Path(tmp) / "out"

            def fake_prepare(args, files):
                return {"built": False, "reason": "ok"}

            def fake_process(args, txt):
                return {
                    "chapter": "vol3_rest1",
                    "skipped": False,
                    "coverage": 66.7,
                    "lint_issues": 2,
                    "lint_rules": {"DEGRADED_WITH_NEARBY_CUE": 2},
                    "gate": "SMALL_SAMPLE",
                }

            orig = batch_run.prepare_cast, batch_run.process_one
            batch_run.prepare_cast, batch_run.process_one = fake_prepare, fake_process
            try:
                code = batch_run.main(
                    [
                        "--dir", str(src), "--pattern", "vol3_*.txt",
                        "--out-dir", str(out), "--cast", str(Path(tmp) / "c.json"),
                    ]
                )
            finally:
                batch_run.prepare_cast, batch_run.process_one = orig
            text = (out / "_summary.md").read_text(encoding="utf-8")
        self.assertEqual(code, 0)
        self.assertIn("Lint / 门禁", text)
        self.assertIn("SMALL_SAMPLE", text)
        self.assertIn("vol3_rest1", text)


class TestBackendFlag(unittest.TestCase):
    """batch_run 的 --backend 必须真的传到 render.py（默认仍是 sherpa）。"""

    def test_render_cmd_uses_backend_flag(self):
        args = SimpleNamespace(cast=Path("cast/arc1.json"), cache_dir=Path("cache/arc1"), backend="edge")
        cmd = batch_run.build_render_cmd(
            args, Path("out/ep01_ds.jsonl"), Path("out/ep01.wav"), py="python"
        )
        self.assertIn("render.py", cmd)
        self.assertEqual(cmd[cmd.index("--backend") + 1], "edge")
        self.assertIn(str(Path("out/ep01_ds.jsonl")), cmd)

    def test_default_backend_is_sherpa(self):
        args = SimpleNamespace(cast=Path("c.json"), cache_dir=Path("cache"))
        cmd = batch_run.build_render_cmd(args, Path("a.jsonl"), Path("a.wav"), py="python")
        self.assertEqual(cmd[cmd.index("--backend") + 1], "sherpa_kokoro")

    def test_choices_match_tts_registry(self):
        self.assertIn("edge", batch_run._backend_choices())
        self.assertIn("sherpa_kokoro", batch_run._backend_choices())


class TestCircuitBreaker(unittest.TestCase):
    """Q5：连续 N 话失败即熔断（默认 3），别把后面十几话全跑成 failed.txt。"""

    def _run(self, *, failing: set[str], extra: list[str] | None = None):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            src.mkdir()
            for i in range(1, 7):
                (src / f"web_ep0{i}_x.txt").write_text("章", encoding="utf-8")
            out = Path(tmp) / "out"
            seen: list[str] = []

            def fake_prepare(args, files):
                return {"built": False, "reason": "ok"}

            def fake_process(args, txt):
                cid = batch_run.chapter_id(txt)
                seen.append(cid)
                # 模拟真实单话耗时：否则 6 个 job 会在主线程醒来前全跑完，
                # 验证不到「熔断后取消排队任务」
                time.sleep(0.05)
                if cid in failing:
                    raise RuntimeError("模拟 edge 通道抽风")
                return {"chapter": cid, "skipped": False, "coverage": 90.0}

            orig = batch_run.prepare_cast, batch_run.process_one
            batch_run.prepare_cast, batch_run.process_one = fake_prepare, fake_process
            try:
                code = batch_run.main(
                    [
                        "--dir", str(src), "--out-dir", str(out),
                        "--cast", str(Path(tmp) / "c.json"), "--workers", "1",
                        *(extra or []),
                    ]
                )
            finally:
                batch_run.prepare_cast, batch_run.process_one = orig
            return code, seen, (out / "_summary.md").read_text(encoding="utf-8")

    def test_trips_after_three_consecutive_failures(self):
        code, seen, summary = self._run(failing={"ep01", "ep02", "ep03"})
        self.assertEqual(code, 4)
        # 第 4 话可能已在途（取消只能拦住排队中的），但后面绝不该再跑
        self.assertGreaterEqual(len(seen), 3)
        self.assertLessEqual(len(seen), 4)
        self.assertNotIn("ep06", seen)
        self.assertIn("熔断", summary)
        self.assertIn("剩余 3 话未跑", summary)

    def test_non_consecutive_failures_do_not_trip(self):
        code, seen, summary = self._run(failing={"ep02", "ep05"})
        self.assertEqual(code, 1)  # 有失败但未熔断
        self.assertEqual(len(seen), 6)
        self.assertNotIn("熔断", summary)

    def test_zero_disables_breaker(self):
        code, seen, summary = self._run(
            failing={"ep01", "ep02", "ep03", "ep04"}, extra=["--max-consecutive-failures", "0"]
        )
        self.assertEqual(code, 1)
        self.assertEqual(len(seen), 6)
        self.assertNotIn("熔断", summary)


if __name__ == "__main__":
    unittest.main(verbosity=2)
