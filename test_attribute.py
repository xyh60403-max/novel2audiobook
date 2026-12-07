#!/usr/bin/env python3
"""novel2audiobook · attribute.py 单元测试（mock 响应，不发真实请求）"""

import io
import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from typing import Any
from unittest import mock

import attribute


def make_rec(
    rid: str,
    rtype: str = "dialogue",
    text: str = "示例台词。",
    speaker: Any = "unknown",
    review_status: str = "pending",
    source: str = "local_rule",
    **extra: Any,
) -> dict[str, Any]:
    rec = {
        "id": rid,
        "type": rtype,
        "text": text,
        "speaker": None if rtype == "narration" else speaker,
        "emotion": None,
        "type_conf": 0.90,
        "speaker_conf": None if rtype == "narration" else 0.0,
        "source": source,
        "review_status": review_status,
        "span": [0, len(text)],
    }
    rec.update(extra)
    return rec


class MockClient:
    """按顺序返回预设响应；元素为 Exception 时抛出。"""

    def __init__(self, responses: list[Any]):
        self.responses = list(responses)
        self.calls: list[Any] = []

    def complete(self, messages):
        self.calls.append(messages)
        if not self.responses:
            raise AssertionError("MockClient 响应已耗尽")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class TestAttribute(unittest.TestCase):
    def test_fills_speaker_and_emotion(self):
        records = [make_rec("a"), make_rec("b", text="第二句。")]
        client = MockClient([
            json.dumps({
                "items": [
                    {"id": "a", "type": "dialogue", "speaker": "雪之下", "speaker_conf": 0.95},
                    {"id": "b", "type": "dialogue", "speaker": "八幡",
                     "speaker_conf": 0.88, "emotion": "无奈"},
                ]
            }, ensure_ascii=False)
        ])
        stats = attribute.attribute_records(records, client)

        self.assertEqual(records[0]["speaker"], "雪之下")
        self.assertEqual(records[0]["speaker_conf"], 0.95)
        self.assertEqual(records[0]["source"], "llm")
        self.assertEqual(records[1]["emotion"], "无奈")
        self.assertEqual(stats["applied_records"], 2)
        self.assertEqual(stats["failed_batches"], 0)

    def test_unknown_speaker_is_kept(self):
        records = [make_rec("a")]
        client = MockClient([
            json.dumps({"items": [{"id": "a", "type": "dialogue", "speaker": "unknown"}]})
        ])
        attribute.attribute_records(records, client)
        self.assertEqual(records[0]["speaker"], "unknown")
        self.assertEqual(records[0]["source"], "local_rule")

    def test_pronoun_speaker_is_rejected(self):
        records = [make_rec("a")]
        client = MockClient([
            json.dumps({"items": [{"id": "a", "type": "dialogue", "speaker": "他"}]},
                       ensure_ascii=False)
        ])
        attribute.attribute_records(records, client)
        self.assertEqual(records[0]["speaker"], "unknown")

    def test_default_layered_threshold_accepts_055(self):
        """2026-12-03 定案：默认分层 0.5/0.6，0.55 的 action 证据应被接受。"""
        records = [make_rec("a"), make_rec("b")]
        client = MockClient([
            json.dumps({"items": [
                {"id": "a", "type": "dialogue", "speaker": "八幡",
                 "evidence": "action", "speaker_conf": 0.55},
                {"id": "b", "type": "dialogue", "speaker": "雪之下",
                 "evidence": "action", "speaker_conf": 0.85},
            ]}, ensure_ascii=False)
        ])
        attribute.attribute_records(records, client)
        self.assertEqual(records[0]["speaker"], "八幡")
        self.assertEqual(records[1]["speaker"], "雪之下")

    def test_conservative_mode_gates_055(self):
        """保守档（显式 0.7/0.7）：0.55 必须被闸门拦下。"""
        records = [make_rec("a"), make_rec("b")]
        client = MockClient([
            json.dumps({"items": [
                {"id": "a", "type": "dialogue", "speaker": "八幡",
                 "evidence": "action", "speaker_conf": 0.55},
                {"id": "b", "type": "dialogue", "speaker": "雪之下",
                 "evidence": "action", "speaker_conf": 0.85},
            ]}, ensure_ascii=False)
        ])
        stats = attribute.attribute_records(
            records, client, min_conf=0.7, min_conf_pronoun=0.7
        )
        self.assertEqual(records[0]["speaker"], "unknown")
        self.assertTrue(records[0]["llm_speaker_unknown"])
        self.assertEqual(records[1]["speaker"], "雪之下")
        self.assertEqual(stats["applied_records"], 1)

    def test_min_conf_zero_disables_gate(self):
        records = [make_rec("a")]
        client = MockClient([
            json.dumps({"items": [{"id": "a", "type": "dialogue", "speaker": "八幡", "speaker_conf": 0.4}]},
                       ensure_ascii=False)
        ])
        attribute.attribute_records(records, client, min_conf=0.0)
        self.assertEqual(records[0]["speaker"], "八幡")

    def test_continuation_inherits_speaker_deterministically_without_llm(self):
        """continuation=True 的跨段承接段不进 LLM，确定性继承前一句说话人；前一句 unknown 则保持 unknown。"""
        records = [
            make_rec("p1-s1", text="第一段很长。"),
            make_rec("p2-s1", text="而且必须今天解决。", continuation=True),
            make_rec("p3-s1", text="另一段无锚点。"),
            make_rec("p4-s1", text="它的承接段。", continuation=True),
        ]
        client = MockClient([
            json.dumps({"items": [
                {"id": "p1-s1", "type": "dialogue", "speaker": "八幡", "speaker_conf": 0.9},
                {"id": "p3-s1", "type": "dialogue", "speaker": "unknown", "speaker_conf": 0.0},
            ]}, ensure_ascii=False)
        ])
        stats = attribute.attribute_records(records, client)
        # 只有 p1-s1 和 p3-s1 进入 LLM，两条 continuation 均不进待标注队列
        self.assertEqual(stats["targets"], 2)
        prompt = client.calls[0][1]["content"]
        self.assertNotIn("id=p2-s1", prompt)
        self.assertNotIn("id=p4-s1", prompt)

        self.assertEqual(records[1]["speaker"], "八幡")
        self.assertEqual(records[1]["speaker_conf"], 1.0)
        self.assertEqual(records[1]["source"], "local_rule")
        self.assertEqual(records[1]["inherited_from"], "p1-s1")
        self.assertEqual(records[3]["speaker"], "unknown")

    def test_inner_type_detected(self):
        records = [make_rec("a", rtype="unknown", text="又是这样。")]
        client = MockClient([
            json.dumps({"items": [{"id": "a", "type": "inner", "speaker": "八幡",
                                   "speaker_conf": 0.8}]}, ensure_ascii=False)
        ])
        attribute.attribute_records(records, client)
        self.assertEqual(records[0]["type"], "inner")
        self.assertEqual(records[0]["speaker"], "八幡")

    def test_unknown_type_can_become_narration(self):
        records = [make_rec("a", rtype="unknown", text="风声。")]
        client = MockClient([
            json.dumps({"items": [{"id": "a", "type": "narration", "speaker": "unknown"}]})
        ])
        attribute.attribute_records(records, client)
        self.assertEqual(records[0]["type"], "narration")
        self.assertIsNone(records[0]["speaker"])
        self.assertIsNone(records[0]["speaker_conf"])

    def test_narration_is_never_a_target(self):
        records = [make_rec("a", rtype="narration", text="旁白。")]
        client = MockClient([])
        stats = attribute.attribute_records(records, client)
        self.assertEqual(stats["targets"], 0)
        self.assertEqual(client.calls, [])

    def test_api_failure_keeps_record(self):
        records = [make_rec("a")]
        client = MockClient([attribute.LLMError("HTTP 500")])
        stats = attribute.attribute_records(records, client)
        self.assertEqual(records[0]["speaker"], "unknown")
        self.assertEqual(records[0]["source"], "local_rule")
        self.assertEqual(stats["failed_batches"], 1)
        self.assertEqual(stats["applied_records"], 0)

    def test_invalid_json_keeps_record(self):
        records = [make_rec("a")]
        client = MockClient(["抱歉，我无法输出 JSON"])
        stats = attribute.attribute_records(records, client)
        self.assertEqual(records[0]["speaker"], "unknown")
        self.assertEqual(stats["failed_batches"], 1)

    def test_manual_records_are_never_sent_or_changed(self):
        records = [
            make_rec("a", speaker="雪之下", review_status="confirmed", source="manual"),
            make_rec("b"),
        ]
        client = MockClient([
            json.dumps({"items": [
                {"id": "a", "type": "dialogue", "speaker": "八幡"},
                {"id": "b", "type": "dialogue", "speaker": "八幡", "speaker_conf": 0.9},
            ]}, ensure_ascii=False)
        ])
        stats = attribute.attribute_records(records, client)

        self.assertEqual(records[0]["speaker"], "雪之下")
        self.assertEqual(records[0]["review_status"], "confirmed")
        self.assertEqual(stats["skipped_manual"], 1)

        # 人工记录不应出现在 prompt 的待标注列表里
        prompt = client.calls[0][1]["content"]
        self.assertIn("id=b", prompt)
        self.assertNotIn("id=a |", prompt.replace(" ", ""))

    def test_manual_record_in_response_is_ignored(self):
        records = [make_rec("a", speaker="雪之下", review_status="corrected", source="manual")]
        client = MockClient([])
        stats = attribute.attribute_records(records, client, redo=True)
        self.assertEqual(stats["targets"], 0)
        self.assertEqual(records[0]["speaker"], "雪之下")

    def test_unknown_id_in_response_is_ignored(self):
        records = [make_rec("a")]
        client = MockClient([
            json.dumps({"items": [{"id": "zzz", "type": "dialogue", "speaker": "无关"}]},
                       ensure_ascii=False)
        ])
        stats = attribute.attribute_records(records, client)
        self.assertEqual(records[0]["speaker"], "unknown")
        self.assertEqual(stats["applied_records"], 0)

    def test_explicit_unknown_is_skipped_unless_redo(self):
        """模型明确回了 unknown：记下状态，重跑不再烧 token，除非 --redo。"""
        records = [make_rec("a")]
        client = MockClient([json.dumps({"items": [{"id": "a", "speaker": "unknown"}]})])
        attribute.attribute_records(records, client)

        self.assertEqual(records[0]["speaker"], "unknown")
        self.assertTrue(records[0]["llm_speaker_unknown"])

        # 不带 redo：不再进入队列
        self.assertEqual(attribute.select_targets(records), [])
        stats = attribute.attribute_records(records, MockClient([]))
        self.assertEqual(stats["targets"], 0)
        self.assertEqual(stats["failed_batches"], 0)

        # 带 redo：重新进入队列
        self.assertEqual(attribute.select_targets(records, redo=True), [0])

    def test_emotion_only_change_stays_in_queue(self):
        """只补了 emotion、模型没给 speaker 字段：不置"试过"标记，仍在队列。"""
        records = [make_rec("a")]
        client = MockClient([
            json.dumps({"items": [{"id": "a", "emotion": "冷淡"}]}, ensure_ascii=False)
        ])
        attribute.attribute_records(records, client)

        self.assertEqual(records[0]["emotion"], "冷淡")
        self.assertNotIn("llm_speaker_unknown", records[0])
        self.assertEqual(attribute.select_targets(records), [0])

    def test_roster_accumulates_across_batches(self):
        """前一批认出的角色名，必须出现在后一批的 prompt 里。"""
        records = [make_rec("a"), make_rec("b"), make_rec("c"), make_rec("d")]
        client = MockClient([
            json.dumps({"items": [{"id": "a", "speaker": "雪之下", "speaker_conf": 0.9}]},
                       ensure_ascii=False),
            json.dumps({"items": [{"id": "b", "speaker": "八幡", "speaker_conf": 0.9}]},
                       ensure_ascii=False),
            json.dumps({"items": [{"id": "c", "speaker": "unknown"}]}),
            json.dumps({"items": [{"id": "d", "speaker": "unknown"}]}),
        ])
        attribute.attribute_records(records, client, batch_size=1)

        third_prompt = client.calls[2][1]["content"]
        self.assertIn("雪之下", third_prompt)
        self.assertIn("八幡", third_prompt)

    def test_consecutive_failures_abort(self):
        records = [make_rec(f"id{i}", text=f"第{i}句。") for i in range(4)]
        client = MockClient([attribute.LLMError("boom") for _ in range(3)])
        stats = attribute.attribute_records(
            records, client, batch_size=1, max_consecutive_failures=2
        )
        self.assertEqual(stats["failed_batches"], 2)
        self.assertEqual(len(client.calls), 2)

    # ---- 上下文窗口与非对称取值 ----

    def _window_records(self, n: int = 20):
        return [
            make_rec(f"r{i:02d}", rtype="narration", text=f"旁白{i}。")
            for i in range(n)
        ]

    def test_window_is_asymmetric_by_default(self):
        """默认前 12 后 4：防长对话开头滑出窗口。"""
        records = self._window_records(20)
        prompt = attribute.build_user_prompt(records, [15], [])
        # 前 12 行 -> 从 r03 开始
        self.assertIn("r03]", prompt)
        self.assertNotIn("r02]", prompt)
        # 后 4 行 -> 到 r19
        self.assertIn("r19]", prompt)

    def test_legacy_symmetric_window_still_works(self):
        records = self._window_records(20)
        prompt = attribute.build_user_prompt(records, [15], [], window=2)
        self.assertIn("r13]", prompt)
        self.assertNotIn("r12]", prompt)
        self.assertIn("r17]", prompt)
        self.assertNotIn("r18]", prompt)

    def test_explicit_asymmetric_window(self):
        records = self._window_records(20)
        prompt = attribute.build_user_prompt(records, [10], [], window_before=1, window_after=1)
        self.assertIn("r09]", prompt)
        self.assertNotIn("r08]", prompt)
        self.assertIn("r11]", prompt)
        self.assertNotIn("r12]", prompt)

    # ---- 旁白复核的两种开关 ----

    def test_narration_hint_only_picks_keyword_lines(self):
        records = [
            make_rec("inner1", rtype="narration", text="心里却在想：完蛋了。"),
            make_rec("plain1", rtype="narration", text="四月的风把樱花吹了一地。"),
            make_rec("inner2", rtype="narration", text="难道他真的没听见？"),
            make_rec("dlg", text="走吧。"),
        ]
        targets = attribute.select_targets(records, narration_hint=True)
        picked = {records[i]["id"] for i in targets}
        self.assertIn("inner1", picked)
        self.assertIn("inner2", picked)
        self.assertNotIn("plain1", picked)  # 无线索词的旁白不送检
        self.assertIn("dlg", picked)

    def test_narration_hint_avoids_single_char_false_positives(self):
        """词组匹配而非单字字符集：街道/非常/昏暗等普通旁白不应误命中。"""
        records = [
            make_rec("fp1", rtype="narration", text="街道上非常昏暗，他早就知道了。"),
            make_rec("hit1", rtype="narration", text="他暗道不好，转身就跑。"),
        ]
        targets = attribute.select_targets(records, narration_hint=True)
        picked = {records[i]["id"] for i in targets}
        self.assertNotIn("fp1", picked)
        self.assertIn("hit1", picked)

    def test_include_narration_takes_all_narration(self):
        records = [
            make_rec("plain1", rtype="narration", text="四月的风把樱花吹了一地。"),
            make_rec("plain2", rtype="narration", text="他关上门。"),
        ]
        self.assertEqual(len(attribute.select_targets(records, include_narration=True)), 2)
        self.assertEqual(len(attribute.select_targets(records, narration_hint=True)), 0)

    def test_prompt_contains_context_and_ids(self):
        records = [
            make_rec("a", rtype="narration", text="旁白一。"),
            make_rec("b", text="台词一。"),
            make_rec("c", rtype="narration", text="旁白二。"),
        ]
        messages = attribute.build_messages(records, [1], ["雪之下", "八幡"])
        system, user = messages[0]["content"], messages[1]["content"]
        self.assertIn("JSON", system)
        self.assertIn("unknown", system)
        self.assertIn("雪之下", user)
        self.assertIn("id=b", user)
        self.assertIn("旁白一。", user)
        # 确认原位时间线顺序：旁白一 -> 待标注 id=b -> 旁白二
        self.assertLess(user.index("旁白一。"), user.index("id=b"))
        self.assertLess(user.index("id=b"), user.index("旁白二。"))

    # ---- 旁白是否参与补标 ----

    def test_narration_is_not_a_target_by_default(self):
        self.assertEqual(attribute.select_targets([make_rec("a", rtype="narration")]), [])

    def test_include_narration_makes_it_a_target(self):
        records = [make_rec("a", rtype="narration", text="心里却在想：完蛋了。")]
        self.assertEqual(
            attribute.select_targets(records, include_narration=True), [0]
        )

    def test_narration_can_become_inner_only_when_enabled(self):
        record = make_rec("a", rtype="narration", text="心里却在想：完蛋了。")
        item = {"id": "a", "type": "inner", "speaker": "八幡", "speaker_conf": 0.8}

        # 默认：旁白不可被改判
        self.assertFalse(attribute.apply_item(record, item))
        self.assertEqual(record["type"], "narration")
        self.assertIsNone(record["speaker"])

        # 显式开启后允许
        self.assertTrue(attribute.apply_item(record, item, allow_narration_change=True))
        self.assertEqual(record["type"], "inner")
        self.assertEqual(record["speaker"], "八幡")

    def test_include_narration_end_to_end(self):
        records = [
            make_rec("a", rtype="narration", text="心里却在想：完蛋了。"),
            make_rec("b", text="走吧。"),
        ]
        client = MockClient([
            json.dumps({"items": [
                {"id": "a", "type": "inner", "speaker": "八幡", "speaker_conf": 0.8},
                {"id": "b", "type": "dialogue", "speaker": "雪之下", "speaker_conf": 0.9},
            ]}, ensure_ascii=False)
        ])
        stats = attribute.attribute_records(records, client, include_narration=True)
        self.assertEqual(records[0]["type"], "inner")
        self.assertEqual(records[1]["speaker"], "雪之下")
        self.assertEqual(stats["applied_records"], 2)


class TestHelpers(unittest.TestCase):
    def test_extract_json_plain(self):
        self.assertEqual(attribute.extract_json('{"items":[]}'), {"items": []})

    def test_extract_json_fenced(self):
        text = '```json\n{"items": [{"id": "a"}]}\n```'
        self.assertEqual(attribute.extract_json(text), {"items": [{"id": "a"}]})

    def test_extract_json_with_prose_around(self):
        text = '好的，结果如下：{"items": [{"id": "a"}]} 希望有帮助。'
        self.assertEqual(attribute.extract_json(text), {"items": [{"id": "a"}]})

    def test_extract_json_top_level_list(self):
        self.assertEqual(attribute.extract_json('[{"id": "a"}]'), [{"id": "a"}])

    def test_extract_json_garbage(self):
        self.assertIsNone(attribute.extract_json("完全不相关的内容"))

    def test_extract_items_shapes(self):
        self.assertEqual(attribute.extract_items({"items": [{"id": "a"}]}), [{"id": "a"}])
        self.assertEqual(attribute.extract_items([{"id": "a"}]), [{"id": "a"}])
        self.assertIsNone(attribute.extract_items({"foo": 1}))

    def test_clean_speaker(self):
        self.assertEqual(attribute.clean_speaker("雪之下"), "雪之下")
        self.assertEqual(attribute.clean_speaker(" “雪之下” "), "雪之下")
        self.assertIsNone(attribute.clean_speaker("unknown"))
        self.assertIsNone(attribute.clean_speaker("UNKNOWN"))
        self.assertIsNone(attribute.clean_speaker(""))
        self.assertIsNone(attribute.clean_speaker(None))
        self.assertIsNone(attribute.clean_speaker("他"))
        self.assertIsNone(attribute.clean_speaker("对方"))

    def test_build_batches_gap_and_size(self):
        # 间隔 <= max_gap 合并成一批（中间夹着的旁白不强制断批）
        self.assertEqual(attribute.build_batches([0, 1, 2, 5], batch_size=10), [[0, 1, 2, 5]])
        # 间隔过大则断开
        self.assertEqual(attribute.build_batches([0, 1, 2, 9], batch_size=10), [[0, 1, 2], [9]])
        # 超过 batch_size 则切分
        self.assertEqual(attribute.build_batches([0, 1, 2], batch_size=2), [[0, 1], [2]])
        # max_gap 可调
        self.assertEqual(
            attribute.build_batches([0, 4], batch_size=10, max_gap=1), [[0], [4]]
        )

    def test_config_from_env(self):
        cfg = attribute.LLMConfig.from_env({
            "OPENAI_BASE_URL": "https://example.test/v1/",
            "OPENAI_API_KEY": "sk-test",
            "OPENAI_MODEL": "some-model",
        })
        self.assertEqual(cfg.base_url, "https://example.test/v1")
        self.assertEqual(cfg.model, "some-model")

    def test_config_missing_model_raises(self):
        with self.assertRaises(attribute.ConfigError):
            attribute.LLMConfig.from_env({"OPENAI_API_KEY": "sk-test"})

    def test_config_missing_key_raises(self):
        with self.assertRaises(attribute.ConfigError):
            attribute.LLMConfig.from_env({"OPENAI_MODEL": "m"})


class TestLLMRetry(unittest.TestCase):
    """网络抖动护栏：超时/断连退避重试；4xx 直接失败不浪费重试。"""

    class _Resp:
        def __init__(self, body: bytes):
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def _client(self, **kw):
        cfg = attribute.LLMConfig(
            base_url="http://h/v1", api_key="sk-t", model="m", retry_backoff=0.0, **kw
        )
        return attribute.ChatClient(cfg)

    @staticmethod
    def _ok_body() -> bytes:
        return json.dumps(
            {
                "choices": [{"message": {"content": "好"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1},
            }
        ).encode()

    def test_network_error_is_retried_then_succeeds(self):
        calls: list[int] = []

        def fake_urlopen(req, timeout=None):
            calls.append(1)
            if len(calls) < 3:
                raise urllib.error.URLError("The read operation timed out")
            return self._Resp(self._ok_body())

        with mock.patch.object(attribute.urllib.request, "urlopen", fake_urlopen):
            out = self._client().complete([{"role": "user", "content": "hi"}])
        self.assertEqual(out, "好")
        self.assertEqual(len(calls), 3)

    def test_retries_exhausted_raises_llm_error(self):
        calls: list[int] = []

        def fake_urlopen(req, timeout=None):
            calls.append(1)
            raise TimeoutError("timed out")

        with mock.patch.object(attribute.urllib.request, "urlopen", fake_urlopen):
            with self.assertRaises(attribute.LLMError) as ctx:
                self._client().complete([{"role": "user", "content": "hi"}])
        self.assertIn("网络错误", str(ctx.exception))
        self.assertEqual(len(calls), 3)

    def test_http_400_is_not_retried(self):
        calls: list[int] = []

        def fake_urlopen(req, timeout=None):
            calls.append(1)
            raise urllib.error.HTTPError(
                "http://h", 400, "Bad Request", {}, io.BytesIO(b'{"error":"bad"}')
            )

        with mock.patch.object(attribute.urllib.request, "urlopen", fake_urlopen):
            with self.assertRaises(attribute.LLMError) as ctx:
                self._client().complete([{"role": "user", "content": "hi"}])
        self.assertIn("HTTP 400", str(ctx.exception))
        self.assertEqual(len(calls), 1)

    def test_retry_env_overrides(self):
        cfg = attribute.LLMConfig.from_env(
            {
                "OPENAI_API_KEY": "sk-t",
                "OPENAI_MODEL": "m",
                "OPENAI_RETRY_ATTEMPTS": "5",
                "OPENAI_RETRY_BACKOFF": "0.25",
            }
        )
        self.assertEqual(cfg.attempts, 5)
        self.assertEqual(cfg.retry_backoff, 0.25)


class TestEvidenceGate(unittest.TestCase):
    """v4.0：用可校验的证据类型替代自报置信度。"""

    def test_label_evidence_verified_is_accepted(self):
        records = [
            make_rec("a", text="「走吧。」昴说。"),
            make_rec("b", rtype="narration", text="他抬起头。"),
        ]
        client = MockClient([
            json.dumps({"items": [
                {"id": "a", "type": "dialogue", "speaker": "昴",
                 "evidence": "label", "speaker_conf": 0.9},
            ]}, ensure_ascii=False)
        ])
        attribute.attribute_records(records, client)
        self.assertEqual(records[0]["speaker"], "昴")
        self.assertEqual(records[0]["evidence"], "label")

    def test_label_evidence_not_in_text_is_rejected(self):
        records = [
            make_rec("a", text="「走吧。」"),
            make_rec("b", rtype="narration", text="风吹过街道。"),
        ]
        client = MockClient([
            json.dumps({"items": [
                {"id": "a", "type": "dialogue", "speaker": "昴",
                 "evidence": "label", "speaker_conf": 0.95},
            ]}, ensure_ascii=False)
        ])
        stats = attribute.attribute_records(records, client)
        self.assertEqual(records[0]["speaker"], "unknown")
        self.assertTrue(records[0]["llm_speaker_unknown"])
        self.assertIn("label", records[0]["evidence_rejected"])
        self.assertEqual(stats["evidence_rejected"], 1)

    def test_none_evidence_with_name_is_rejected(self):
        records = [make_rec("a", text="「嗯。」")]
        client = MockClient([
            json.dumps({"items": [
                {"id": "a", "type": "dialogue", "speaker": "昴", "evidence": "none"},
            ]}, ensure_ascii=False)
        ])
        attribute.attribute_records(records, client)
        self.assertEqual(records[0]["speaker"], "unknown")

    def test_action_evidence_requires_name_in_neighbor(self):
        records = [
            make_rec("a", text="「好。」"),
            make_rec("b", rtype="narration", text="帕克点了点头。"),
        ]
        client = MockClient([
            json.dumps({"items": [
                {"id": "a", "type": "dialogue", "speaker": "帕克",
                 "evidence": "action", "speaker_conf": 0.9},
            ]}, ensure_ascii=False)
        ])
        attribute.attribute_records(records, client)
        self.assertEqual(records[0]["speaker"], "帕克")
        self.assertEqual(records[0]["evidence"], "action")

    def test_pronoun_evidence_marks_needs_review(self):
        records = [make_rec("a", text="「我回来了。」")]
        client = MockClient([
            json.dumps({"items": [
                {"id": "a", "type": "dialogue", "speaker": "昴",
                 "evidence": "pronoun", "speaker_conf": 0.9},
            ]}, ensure_ascii=False)
        ])
        stats = attribute.attribute_records(records, client)
        self.assertEqual(records[0]["speaker"], "昴")
        self.assertTrue(records[0]["needs_review"])
        self.assertEqual(stats["needs_review"], 1)

    def test_gate_warn_keeps_name_but_records_rejection(self):
        records = [make_rec("a", text="「走吧。」")]
        client = MockClient([
            json.dumps({"items": [
                {"id": "a", "type": "dialogue", "speaker": "昴",
                 "evidence": "label", "speaker_conf": 0.95},
            ]}, ensure_ascii=False)
        ])
        attribute.attribute_records(records, client, evidence_gate="warn")
        self.assertEqual(records[0]["speaker"], "昴")
        self.assertTrue(records[0]["evidence_rejected"])

    def test_gate_off_ignores_evidence(self):
        records = [make_rec("a", text="「走吧。」")]
        client = MockClient([
            json.dumps({"items": [
                {"id": "a", "type": "dialogue", "speaker": "昴", "evidence": "none"},
            ]}, ensure_ascii=False)
        ])
        attribute.attribute_records(records, client, evidence_gate="off")
        self.assertEqual(records[0]["speaker"], "昴")

    def test_unknown_evidence_value_falls_back_to_legacy(self):
        records = [make_rec("a", text="「走吧。」")]
        client = MockClient([
            json.dumps({"items": [
                {"id": "a", "type": "dialogue", "speaker": "昴", "evidence": "猜的"},
            ]}, ensure_ascii=False)
        ])
        attribute.attribute_records(records, client)
        self.assertEqual(records[0]["speaker"], "昴")

    def test_attr_meta_recorded(self):
        records = [make_rec("a", text="「走吧。」")]
        client = MockClient([
            json.dumps({"items": [
                {"id": "a", "type": "dialogue", "speaker": "昴",
                 "evidence": "pronoun", "speaker_conf": 0.9},
            ]}, ensure_ascii=False)
        ])
        attribute.attribute_records(
            records, client, meta={"prompt_ver": "v4.0", "model": "deepseek-chat"}
        )
        self.assertEqual(records[0]["attr_meta"]["prompt_ver"], "v4.0")


class TestAliases(unittest.TestCase):
    """v4.0：章级称谓对照。"""

    def test_aliases_injected_into_prompt(self):
        records = [make_rec("a", text="「少女，站住。」")]
        prompt = attribute.build_user_prompt(
            records, [0], ["昴", "爱蜜莉雅"], aliases={"少女": "爱蜜莉雅"}
        )
        self.assertIn("【本章称谓对照】", prompt)
        self.assertIn("少女=爱蜜莉雅", prompt)

    def test_prompt_has_no_alias_block_when_empty(self):
        records = [make_rec("a")]
        prompt = attribute.build_user_prompt(records, [0], ["昴"])
        self.assertNotIn("【本章称谓对照】", prompt)

    def test_alias_replaces_returned_nickname(self):
        records = [make_rec("a", text="「少女，站住。」")]
        client = MockClient([
            json.dumps({"items": [
                {"id": "a", "type": "dialogue", "speaker": "少女",
                 "evidence": "pronoun", "speaker_conf": 0.9},
            ]}, ensure_ascii=False)
        ])
        attribute.attribute_records(records, client, aliases={"少女": "爱蜜莉雅"})
        self.assertEqual(records[0]["speaker"], "爱蜜莉雅")

    def test_scan_aliases_parses_response(self):
        records = [make_rec("a", text="「少女，站住。」")]
        client = MockClient([
            json.dumps({"aliases": {"少女": "爱蜜莉雅", "他": "昴", "小哥": "昴"}},
                       ensure_ascii=False)
        ])
        result = attribute.scan_aliases(records, client, ["昴", "爱蜜莉雅"])
        self.assertEqual(result, {"少女": "爱蜜莉雅", "小哥": "昴"})

    def test_scan_aliases_bad_response_returns_empty(self):
        records = [make_rec("a")]
        client = MockClient(["这不是 JSON"])
        self.assertEqual(attribute.scan_aliases(records, client, []), {})

    def test_alias_file_roundtrip(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            path = Path(tmp) / "ch.aliases.json"
            attribute.save_aliases(path, {"少女": "爱蜜莉雅"})
            self.assertEqual(attribute.load_aliases(path), {"少女": "爱蜜莉雅"})


class TestActiveAndBlocks(unittest.TestCase):
    """v4.1：近期活跃角色提示 + 连续无名对话块复核。"""

    def test_inner_candidate_needs_no_quote_and_first_person(self):
        self.assertTrue(attribute.is_inner_candidate({"text": "我想我应该走了。"}))
        self.assertFalse(attribute.is_inner_candidate({"text": "「我想我应该走了。」"}))
        self.assertFalse(attribute.is_inner_candidate({"text": "他点了点头。"}))

    def test_find_unknown_blocks_groups_consecutive_unknowns(self):
        records = [
            make_rec("a", speaker="昴"),
            make_rec("b"), make_rec("c"), make_rec("d"),
            make_rec("e", speaker="帕克"),
        ]
        blocks = attribute.find_unknown_blocks(records, min_len=3)
        self.assertEqual(blocks, [[1, 2, 3]])

    def test_find_unknown_blocks_breaks_on_known_speaker(self):
        records = [
            make_rec("a"), make_rec("b"), make_rec("c"),
            make_rec("d", speaker="昴"),
            make_rec("e"), make_rec("f"), make_rec("g"),
        ]
        blocks = attribute.find_unknown_blocks(records, min_len=3)
        self.assertEqual(blocks, [[0, 1, 2], [4, 5, 6]])

    def test_find_unknown_blocks_requires_min_len(self):
        records = [make_rec("a"), make_rec("b")]
        self.assertEqual(attribute.find_unknown_blocks(records, min_len=3), [])

    def test_recent_active_speakers(self):
        records = [
            make_rec("a", speaker="昴"),
            make_rec("b", rtype="narration", text="少女抬起头看向他。"),
            make_rec("c"),
        ]
        active = attribute.recent_active_speakers(records, upto=2, roster=["昴", "少女"])
        # 最近的排前面：先命中旁白里的「少女」，再往前才是「昴」
        self.assertEqual(active[0], "少女")
        self.assertIn("昴", active)

    def test_prompt_includes_active_hint(self):
        records = [make_rec("a")]
        prompt = attribute.build_user_prompt(records, [0], ["昴"], active=["昴", "帕克"])
        self.assertIn("【近期活跃角色】", prompt)
        self.assertIn("帕克", prompt)

    def test_block_messages_mark_block_ids(self):
        records = [make_rec(f"p{i}") for i in range(6)]
        msgs = attribute.build_block_messages(records, [2, 3], ["昴"])
        user = msgs[1]["content"]
        self.assertIn(">>> [p2]", user)
        self.assertIn(">>> [p3]", user)
        self.assertNotIn(">>> [p1]", user)

    def test_recheck_blocks_applies_speaker(self):
        records = [
            make_rec("a", text="「你是笨蛋吗？」"),
            make_rec("b", text="「我才不是。」"),
            make_rec("c", text="「大笨蛋。」"),
        ]
        client = MockClient([
            json.dumps({"items": [
                {"id": "a", "speaker": "帕克", "type": "dialogue",
                 "evidence": "pronoun"},
                {"id": "b", "speaker": "昴", "type": "dialogue",
                 "evidence": "pronoun"},
                {"id": "c", "speaker": "帕克", "type": "dialogue",
                 "evidence": "pronoun"},
            ]}, ensure_ascii=False)
        ])
        gained = attribute.recheck_unknown_blocks(
            records, client, roster=["昴", "帕克"]
        )
        self.assertEqual(gained, 3)
        self.assertEqual([r["speaker"] for r in records], ["帕克", "昴", "帕克"])


class TestUsageAndMinLen(unittest.TestCase):
    """成本打点与对话块最小长度的 A/B 开关。"""

    def test_accumulate_usage_sums_tokens(self):
        config = attribute.LLMConfig(
            base_url="http://x", api_key="k", model="m", temperature=0.0, timeout=1
        )
        client = attribute.ChatClient(config)
        client._accumulate_usage({"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120})
        client._accumulate_usage({"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60})
        client._accumulate_usage(None)  # 老接口/异常响应不炸
        self.assertEqual(client.usage["calls"], 3)
        self.assertEqual(client.usage["prompt_tokens"], 150)
        self.assertEqual(client.usage["completion_tokens"], 30)
        self.assertEqual(client.usage["total_tokens"], 180)

    def test_attribute_records_exposes_usage(self):
        records = [make_rec("a")]
        client = MockClient([
            json.dumps({"items": [{"id": "a", "speaker": "昴", "type": "dialogue",
                                   "evidence": "pronoun", "speaker_conf": 0.9}]},
                       ensure_ascii=False)
        ])
        client.usage = {"calls": 1, "prompt_tokens": 10, "completion_tokens": 5,
                        "total_tokens": 15}
        stats = attribute.attribute_records(records, client, aliases={}, evidence_gate="off")
        self.assertEqual(stats["usage"]["calls"], 1)
        self.assertEqual(stats["usage"]["prompt_tokens"], 10)

    def test_block_min_len_two_covers_two_line_block(self):
        records = [
            make_rec("a", text="「你是谁？」"),
            make_rec("b", text="「关你什么事。」"),
        ]
        client = MockClient([
            json.dumps({"items": [
                {"id": "a", "speaker": "帕克", "type": "dialogue", "evidence": "pronoun"},
                {"id": "b", "speaker": "昴", "type": "dialogue", "evidence": "pronoun"},
            ]}, ensure_ascii=False)
        ])
        gained = attribute.recheck_unknown_blocks(
            records, client, roster=["昴", "帕克"], evidence_gate="off", min_len=2
        )
        self.assertEqual(gained, 2)
        self.assertEqual([r["speaker"] for r in records], ["帕克", "昴"])

    def test_block_min_len_three_skips_two_line_block(self):
        records = [
            make_rec("a", text="「你是谁？」"),
            make_rec("b", text="「关你什么事。」"),
        ]
        client = MockClient([])  # 不应发生调用
        gained = attribute.recheck_unknown_blocks(
            records, client, roster=["昴", "帕克"], evidence_gate="off", min_len=3
        )
        self.assertEqual(gained, 0)


class TestCandidatePreservation(unittest.TestCase):
    """v4.2：被闸门/置信度降级的原始候选要保留到 attr_candidate，顶层契约不变。"""

    def test_gate_rejection_keeps_candidate(self):
        rec = make_rec("a", text="「随便一句话。」")
        item = {"id": "a", "speaker": "帕克", "type": "dialogue", "evidence": "none"}
        attribute.apply_item(rec, item, evidence_gate="enforce", min_conf=0.7)
        self.assertEqual(rec["speaker"], "unknown")  # 顶层仍是 unknown
        self.assertEqual(rec["attr_candidate"]["speaker"], "帕克")
        self.assertIn("none", rec["attr_candidate"]["reason"])

    def test_low_confidence_keeps_candidate(self):
        rec = make_rec("b", text="「随便一句话。」")
        item = {"id": "b", "speaker": "昴", "type": "dialogue",
                "evidence": "pronoun", "speaker_conf": 0.5}
        attribute.apply_item(rec, item, evidence_gate="enforce", min_conf=0.7)
        self.assertEqual(rec["speaker"], "unknown")
        self.assertEqual(rec["attr_candidate"]["speaker"], "昴")
        self.assertEqual(rec["attr_candidate"]["reason"], "low_conf")
        self.assertEqual(rec["attr_candidate"]["speaker_conf"], 0.5)

    def test_accepted_drops_candidate(self):
        rec = make_rec("c", text="「随便一句话。」")
        rec["attr_candidate"] = {"speaker": "小混混", "evidence": "none",
                                 "speaker_conf": 0.5, "reason": "low_conf"}
        item = {"id": "c", "speaker": "昴", "type": "dialogue",
                "evidence": "pronoun", "speaker_conf": 0.9}
        attribute.apply_item(rec, item, evidence_gate="enforce", min_conf=0.7)
        self.assertEqual(rec["speaker"], "昴")
        self.assertNotIn("attr_candidate", rec)


class TestLayeredMinConf(unittest.TestCase):
    """分层阈值：pronoun 单独卡得更严时，action 不受影响。"""

    def test_pronoun_gated_by_its_own_threshold(self):
        rec = make_rec("a", text="「随便一句话。」")
        item = {"id": "a", "speaker": "昴", "type": "dialogue",
                "evidence": "pronoun", "speaker_conf": 0.55}
        attribute.apply_item(rec, item, evidence_gate="off", min_conf=0.5,
                             min_conf_pronoun=0.6)
        self.assertEqual(rec["speaker"], "unknown")
        self.assertEqual(rec["attr_candidate"]["speaker"], "昴")
        self.assertEqual(rec["attr_candidate"]["reason"], "low_conf")

    def test_action_uses_global_threshold(self):
        rec = make_rec("b", text="「随便一句话。」", speaker="unknown")
        item = {"id": "b", "speaker": "小混混", "type": "dialogue",
                "evidence": "action", "speaker_conf": 0.55}
        attribute.apply_item(rec, item, evidence_gate="off", min_conf=0.5,
                             min_conf_pronoun=0.6)
        self.assertEqual(rec["speaker"], "小混混")


class TestRefText(unittest.TestCase):
    """T2 外语原文复核：触发集、窗口、摘句校验、落盘规则。"""

    WINDOW = "「じゃ、二対二なら対等な条件かな？」\n中性的な高い声が路地の空気を震わせた。"

    def test_ref_quote_accepts_speaker_side_cue(self):
        self.assertTrue(attribute.verify_ref_quote("中性的な高い声", self.WINDOW))
        # 第一人称也算说话人侧线索
        self.assertTrue(attribute.verify_ref_quote("俺は一文無し", "「なにせ俺は一文無しだぞ」"))
        # 只有剧情词（二対二なら対等）不算线索
        self.assertFalse(attribute.verify_ref_quote("二対二なら対等", self.WINDOW))

    def test_ref_quote_rejects_other_name_only(self):
        window = "少女の言い分に口惜しげに舌を打ち、男たちは路地を出た。"
        self.assertFalse(attribute.verify_ref_quote("少女の言い分に", window))

    def test_ref_quote_rejects_fabrication(self):
        self.assertFalse(attribute.verify_ref_quote("俺無双", self.WINDOW))
        self.assertFalse(attribute.verify_ref_quote("", self.WINDOW))

    def test_ref_window_is_before_heavy(self):
        paras = [f"p{i}" for i in range(20)]
        win = attribute.ref_window_for(paras, 10, 20)
        parts = win.split("\n")
        self.assertEqual(len(parts), 5)          # 本段 + 前 3 + 后 1
        self.assertIn("p9", parts)                # 前重后轻
        self.assertIn("p11", parts, )

    def test_select_targets_only_unknown(self):
        """v4.4：T2 只送残余 unknown；已判出的（哪怕 needs_review）白花调用，不送。"""
        records = [
            make_rec("a", text="「甲。」"),                                   # unknown → 选
            make_rec("b", text="「乙。」", speaker="昴", needs_review=True),   # 已判出 → 不选
            make_rec("c", text="「丙。」", speaker="帕克", evidence="label",
                     speaker_conf=0.9),                                     # 不选
            make_rec("d", text="「丁。」", speaker="小混混", evidence="action",
                     speaker_conf=0.75),                                    # 不选
            make_rec("e", text="「戊。」", speaker="水果店老板",
                     review_status="corrected"),                            # 人工 → 不选
        ]
        self.assertEqual(attribute.select_ref_targets(records), [0])

    def test_apply_ref_item_fills_unknown(self):
        rec = make_rec("x", text="「那，二对二就条件对等啰？」")
        info = attribute.apply_ref_item(
            rec,
            {"speaker": "帕克", "evidence": "ref_cue", "ref_quote": "中性的な高い声",
             "speaker_conf": 0.8},
            ref_window=self.WINDOW,
        )
        self.assertTrue(info["applied"])
        self.assertEqual(rec["speaker"], "帕克")
        self.assertTrue(rec["needs_review"])
        self.assertEqual(rec["evidence"], "ref_cue")

    def test_apply_ref_item_rejects_low_conf(self):
        rec = make_rec("y", text="「那，二对二就条件对等啰？」")
        info = attribute.apply_ref_item(
            rec,
            {"speaker": "帕克", "evidence": "ref_cue", "ref_quote": "中性的な高い声",
             "speaker_conf": 0.55},
            ref_window=self.WINDOW,
        )
        self.assertFalse(info["applied"])
        self.assertEqual(rec["speaker"], "unknown")

    def test_apply_ref_item_protects_manual(self):
        rec = make_rec("z", text="「随便。」", review_status="corrected", speaker="昴")
        info = attribute.apply_ref_item(
            rec,
            {"speaker": "帕克", "evidence": "label", "ref_quote": "", "speaker_conf": 0.95},
            ref_window=self.WINDOW,
        )
        self.assertFalse(info["applied"])
        self.assertEqual(rec["speaker"], "昴")

    def test_ref_quote_rejects_narration_attribution(self):
        """「…と彼女は言ったのだ」只是转述，不能当说话人线索。"""
        window = "自分の持ち物であるはずの徽章、その価値がわからないと彼女は言ったのだ"
        self.assertFalse(attribute.verify_ref_quote("その価値がわからないと彼女は言ったのだ", window))
        self.assertTrue(attribute.verify_ref_quote("ボクを現界させるんだよ", "「ボクを現界させるんだよ」"))

    def test_cast_aliases_loaded(self):
        cast = {
            "characters": {
                "昴": {"voice": "sid:60", "aliases": ["菜月昴", "小哥"]},
                "帕克": {"voice": "sid:59"},
            }
        }
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            path = Path(tmp) / "cast.json"
            path.write_text(json.dumps(cast, ensure_ascii=False), encoding="utf-8-sig")
            aliases = attribute.load_cast_aliases(path)
        self.assertEqual(aliases, {"菜月昴": "昴", "小哥": "昴"})

    def test_ref_cue_cannot_override_existing_guess(self):
        """ref_cue 只能补空/佐证，不能单凭语气推翻已判出的人（摘句可能来自相邻台词）。"""
        rec = make_rec("w", text="「正确答案。」", speaker="帕克",
                       evidence="pronoun", speaker_conf=0.6, needs_review=True)
        info = attribute.apply_ref_item(
            rec,
            {"speaker": "爱蜜莉雅", "evidence": "ref_cue", "ref_quote": "中性的な高い声",
             "speaker_conf": 0.85},
            ref_window=self.WINDOW,
        )
        self.assertFalse(info["applied"])
        self.assertEqual(rec["speaker"], "帕克")

    def test_hard_evidence_cannot_override(self):
        """v4.4：T2 只补空；任何证据都不能推翻已判出的说话人。"""
        rec = make_rec("v", text="「正确答案。」", speaker="爱蜜莉雅",
                       evidence="pronoun", speaker_conf=0.6, needs_review=True)
        info = attribute.apply_ref_item(
            rec,
            {"speaker": "帕克", "evidence": "label", "ref_quote": "", "speaker_conf": 0.9},
            ref_window=self.WINDOW,
        )
        self.assertFalse(info["applied"])
        self.assertEqual(rec["speaker"], "爱蜜莉雅")
        self.assertEqual(info["reason"], "already_known")

    def test_action_evidence_without_quote_is_rejected(self):
        """模型自报 action 但没有可校验的原文摘句 → 不落盘。"""
        rec = make_rec("u", text="「随便。」")
        info = attribute.apply_ref_item(
            rec,
            {"speaker": "帕克", "evidence": "action", "ref_quote": "", "speaker_conf": 0.9},
            ref_window=self.WINDOW,
        )
        self.assertFalse(info["applied"])
        self.assertEqual(info["reason"], "no_ref_cue")


class TestTraits(unittest.TestCase):
    """cast.json 的 traits（角色小传/口癖）注入，未填时完全向后兼容。"""

    def test_traits_injected_into_roster(self):
        records = [make_rec("a")]
        text = attribute.build_user_prompt(
            records, [0], ["菜月昴", "帕克"],
            traits={"帕克": "掌上猫精灵，语气调侃，常称爱蜜莉雅为莉雅"},
        )
        self.assertIn("帕克（掌上猫精灵，语气调侃，常称爱蜜莉雅为莉雅）", text)
        self.assertNotIn("菜月昴（", text)

    def test_without_traits_unchanged(self):
        records = [make_rec("a")]
        with_t = attribute.build_user_prompt(records, [0], ["菜月昴", "帕克"], traits={})
        without = attribute.build_user_prompt(records, [0], ["菜月昴", "帕克"])
        self.assertEqual(with_t, without)
        self.assertIn("【已知角色】菜月昴、帕克", without)

    def test_load_traits_from_cast(self):
        cast = {
            "narrator": {"voice": "sid:50"},
            "characters": {
                "帕克": {"voice": "sid:59", "traits": "掌上猫精灵"},
                "昴": {"voice": "sid:60", "traits": "   "},
            },
        }
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            path = Path(tmp) / "cast.json"
            path.write_text(json.dumps(cast, ensure_ascii=False), encoding="utf-8-sig")
            traits = attribute.load_traits_from_cast(path)
        self.assertEqual(traits, {"帕克": "掌上猫精灵"})


class TestAliasTextSampling(unittest.TestCase):
    """别名扫描的正文取样：≤16000 整章；超长话首/中/尾三段。"""

    def _records(self, n: int, size: int) -> list[dict[str, Any]]:
        return [make_rec(f"p{i}", text="甲" * size) for i in range(n)]

    def test_short_chapter_full_text(self):
        recs = self._records(3, 1000)  # 3003 字
        text = attribute._chapter_text(recs)
        self.assertEqual(text.count("甲"), 3000)

    def test_long_chapter_uses_three_segments(self):
        recs = self._records(20, 1000)  # 20019 字
        text = attribute._chapter_text(recs, 16000)
        self.assertIn("…", text)                       # 分段标记
        self.assertLessEqual(text.count("甲"), 16000)   # 锁在预算内
        self.assertGreaterEqual(text.count("甲"), 15900)
        # 尾段必须包含最后一条记录的内容（后半段称谓不能丢）
        self.assertTrue(text.endswith("甲" * 1000))

    def test_alias_sampling_budget(self):
        """默认 8000；放开到 16000 时整章进 prompt（可用 --alias-max-chars 切换）。"""
        self.assertEqual(attribute.ALIAS_MAX_CHARS, 8000)
        recs = self._records(20, 1000)  # 20019 字
        tight = attribute._chapter_text(recs, 8000)
        loose = attribute._chapter_text(recs, 16000)
        self.assertLessEqual(tight.count("甲"), 8100)
        self.assertGreaterEqual(loose.count("甲"), 15900)


class TestEscalateReview(unittest.TestCase):
    """纯中文强模型二审：触发集、上下文、落盘护栏。"""

    def test_select_targets_covers_unknown_and_review(self):
        records = [
            make_rec("a", text="「甲。」"),                                    # unknown → 选
            make_rec("b", text="「乙。」", speaker="昴", needs_review=True),    # 已知 → 不选（只补不改）
            make_rec("c", text="「丙。」", speaker="帕克", evidence="label",
                     speaker_conf=0.95),                                      # 稳定 → 不选
            make_rec("d", text="「丁。」", speaker="小混混",
                     review_status="corrected"),                              # 人工 → 不选
        ]
        self.assertEqual(attribute.select_escalate_targets(records), [0])

    def test_messages_include_context_and_traits(self):
        records = [make_rec(f"p{i:02d}", text=f"第{i}句。") for i in range(40)]
        msgs = attribute.build_escalate_messages(
            records, 20, ["菜月昴", "帕克"], traits={"帕克": "掌上猫精灵"}
        )
        user = msgs[1]["content"]
        self.assertIn("帕克（掌上猫精灵）", user)
        self.assertIn(">>> 第20句。", user)
        self.assertIn("第5句。", user)    # 前 15 句
        self.assertIn("第35句。", user)   # 后 15 句

    def test_apply_fills_unknown(self):
        rec = make_rec("x", text="「随便。」")
        info = attribute.apply_escalate_item(
            rec, {"speaker": "帕克", "evidence": "action", "reason": "旁白写猫在说话",
                  "speaker_conf": 0.8},
            roster=["帕克"],
            neighbor_texts=["帕克甩了甩尾巴。"],
        )
        self.assertTrue(info["applied"])
        self.assertEqual(rec["speaker"], "帕克")
        self.assertTrue(rec["escalate_reviewed"])
        self.assertTrue(rec["needs_review"])

    def test_apply_rejects_none_evidence(self):
        rec = make_rec("y", text="「随便。」")
        info = attribute.apply_escalate_item(
            rec, {"speaker": "帕克", "evidence": "none", "speaker_conf": 0.9}
        )
        self.assertFalse(info["applied"])
        self.assertEqual(rec["speaker"], "unknown")

    def test_apply_protects_manual(self):
        rec = make_rec("z", text="「随便。」", speaker="昴", review_status="confirmed")
        info = attribute.apply_escalate_item(
            rec, {"speaker": "帕克", "evidence": "label", "speaker_conf": 0.95}
        )
        self.assertFalse(info["applied"])
        self.assertEqual(rec["speaker"], "昴")
        self.assertEqual(info["reason"], "manual_protected")


class TestTrustHighConfLabel(unittest.TestCase):
    """label 被否决但 conf>=0.9：默认丢弃，开关打开时采纳并标 needs_review。"""

    def _item(self):
        return {"id": "a", "speaker": "帕克", "type": "dialogue",
                "evidence": "label", "speaker_conf": 0.9}

    def test_default_drops_it(self):
        rec = make_rec("a", text="「随便。」")
        attribute.apply_item(rec, self._item(), evidence_gate="enforce")
        self.assertEqual(rec["speaker"], "unknown")
        self.assertTrue(rec.get("attr_candidate"))

    def test_trusted_keeps_it_with_review_flag(self):
        rec = make_rec("a", text="「随便。」")
        attribute.apply_item(rec, self._item(), evidence_gate="enforce",
                             trust_high_conf_label=True)
        self.assertEqual(rec["speaker"], "帕克")
        self.assertTrue(rec["needs_review"])
        self.assertIn("label", rec["evidence_weak"])


class TestLabelToActionFallback(unittest.TestCase):
    """label 未通过时按 action 复验：名字在相邻旁白里就采纳，并标降级。"""

    def test_label_fails_action_passes(self):
        rec = make_rec("b", text="「我命令你马上离开，先生！」")
        item = {"id": "b", "speaker": "维能", "type": "dialogue",
                "evidence": "label", "speaker_conf": 0.95}
        attribute.apply_item(
            rec, item, evidence_gate="enforce",
            neighbor_texts=["维能姨丈的牙关节发出一阵得得的声音。"],
        )
        self.assertEqual(rec["speaker"], "维能")
        self.assertEqual(rec["evidence"], "action")
        self.assertEqual(rec.get("evidence_downgraded"), "label->action")
        self.assertTrue(rec.get("needs_review"))

    def test_label_fails_action_also_fails(self):
        rec = make_rec("c", text="「我命令你马上离开，先生！」")
        item = {"id": "c", "speaker": "维能", "type": "dialogue",
                "evidence": "label", "speaker_conf": 0.95}
        attribute.apply_item(
            rec, item, evidence_gate="enforce",
            neighbor_texts=["雨点打在窗户上。"],
        )
        self.assertEqual(rec["speaker"], "unknown")


class TestEscalateBatching(unittest.TestCase):
    """二审批量打包：分块、prompt 内容、单次请求回填多条。"""

    def test_group_targets(self):
        blocks = attribute.group_escalate_targets([0, 1, 2, 20, 21, 40], batch_size=8, gap=8)
        self.assertEqual(blocks, [[0, 1, 2], [20, 21], [40]])

    def test_group_respects_batch_size(self):
        blocks = attribute.group_escalate_targets(list(range(20)), batch_size=8, gap=8)
        self.assertEqual([len(b) for b in blocks], [8, 8, 4])

    def test_batch_messages_mark_ids(self):
        records = [make_rec(f"p{i:02d}", text=f"第{i}句。") for i in range(6)]
        msgs = attribute.build_escalate_batch_messages(records, [1, 3], ["昴"], ref_text="JP 原文片段")
        user = msgs[1]["content"]
        self.assertIn(">>> [p01] 第1句。", user)
        self.assertIn(">>> [p03] 第3句。", user)
        self.assertIn("JP 原文片段", user)
        self.assertIn("JSON 数组", user)

    def test_batched_apply(self):
        records = [
            make_rec("a", text="「甲。」"),
            make_rec("b", text="「乙。」"),
        ]
        payload = [
            {"id": "a", "speaker": "帕克", "evidence": "pronoun", "speaker_conf": 0.9, "reason": "轮次"},
            {"id": "b", "speaker": "昴", "evidence": "pronoun", "speaker_conf": 0.9, "reason": "轮次"},
        ]
        class Fake:
            usage = {}
            def complete(self, messages):
                import json as _j
                return _j.dumps(payload, ensure_ascii=False)
        stats = attribute.recheck_with_escalate_batched(records, Fake(), roster=["帕克", "昴"])
        self.assertEqual(stats["calls"], 1)
        self.assertEqual(stats["filled"], 2)
        self.assertEqual(records[0]["speaker"], "帕克")
        self.assertEqual(records[1]["speaker"], "昴")


class TestTraitsFilter(unittest.TestCase):
    """C2：traits 动态过滤（四合一匹配，只过滤 traits，不动角色名）。"""

    def test_small_cast_is_untouched(self):
        traits = {"甲": "小传甲", "乙": "小传乙"}
        out = attribute.filter_traits_for_chapter(traits, [make_rec("a", text="甲说话")])
        self.assertEqual(out, traits)

    def test_canonical_name_in_text_kept(self):
        traits = {"哈利·波特": "少年", "群像角色01": "占位"}
        out = attribute.filter_traits_for_chapter(
            traits, [make_rec("a", text="哈利·波特抬起头。")], threshold=0
        )
        self.assertIn("哈利·波特", out)
        self.assertNotIn("群像角色01", out)

    def test_cast_alias_kept(self):
        traits = {"鲁贝斯·哈格力": "巨人", "群像角色01": "占位"}
        out = attribute.filter_traits_for_chapter(
            traits,
            [make_rec("a", text="哈格力笑了。")],
            cast_aliases={"哈格力": "鲁贝斯·哈格力", "巨人": "鲁贝斯·哈格力"},
            threshold=0,
        )
        self.assertEqual(list(out), ["鲁贝斯·哈格力"])

    def test_chapter_alias_kept(self):
        traits = {"莎缇拉": "银发少女", "群像角色01": "占位"}
        out = attribute.filter_traits_for_chapter(
            traits,
            [make_rec("a", text="少女抬起头。")],
            chapter_aliases={"少女": "莎缇拉"},
            threshold=0,
        )
        self.assertEqual(list(out), ["莎缇拉"])

    def test_existing_speaker_kept(self):
        traits = {"昴": "少年", "群像角色01": "占位"}
        out = attribute.filter_traits_for_chapter(
            traits, [make_rec("a", speaker="昴")], threshold=0
        )
        self.assertEqual(list(out), ["昴"])

    def test_absent_role_dropped(self):
        traits = {f"群像角色{i:02d}": "占位" for i in range(20)}
        out = attribute.filter_traits_for_chapter(
            traits, [make_rec("a", text="本章没有这些人。")], threshold=0
        )
        self.assertEqual(out, {})

    def test_threshold_is_configurable(self):
        traits = {f"角色{i:02d}": "占位" for i in range(20)}
        # 默认阈值 15 下会被过滤；阈值设成 30 则原样返回
        self.assertEqual(len(attribute.filter_traits_for_chapter(traits, [], threshold=30)), 20)
        self.assertEqual(attribute.filter_traits_for_chapter(traits, [], threshold=15), {})

    def test_real_crowd_cast_filters_to_chapter_roles(self):
        root = Path(__file__).resolve().parent
        cast = root / "out" / "c2" / "cast_hp_crowd30.json"
        chapter = root / "out" / "hp_test.jsonl"
        if not cast.exists() or not chapter.exists():
            self.skipTest("没有 C2 实验素材")
        traits = attribute.load_traits_from_cast(cast)
        records = [
            json.loads(line)
            for line in chapter.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        kept = attribute.filter_traits_for_chapter(
            traits,
            records,
            cast_aliases=attribute.load_cast_aliases(cast),
            chapter_aliases={},
        )
        self.assertEqual(len(traits), 30)
        self.assertEqual(
            sorted(kept),
            sorted(["哈利·波特", "鲁贝斯·哈格力", "维能·杜斯利", "帕尤妮亚·杜斯利"]),
        )

    def test_dry_run_prompt_contains_only_filtered_traits(self):
        """dry-run 不发请求，用它验证：过滤后 prompt 里没有干扰角色的 traits。"""
        import contextlib
        import io

        root = Path(__file__).resolve().parent
        cast = root / "out" / "c2" / "cast_hp_crowd30.json"
        chapter = root / "out" / "hp_test.jsonl"
        if not cast.exists() or not chapter.exists():
            self.skipTest("没有 C2 实验素材")

        def dry(extra: list[str]) -> str:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = attribute.main(
                    [str(chapter), "--cast", str(cast), "--dry-run"] + extra
                )
            self.assertEqual(code, 0)
            return buf.getvalue()

        base = dry([])
        filtered = dry(["--traits-filter"])
        self.assertIn("群像占位", base)
        self.assertIn("[dry-run][traits] 注入 4/30 条", filtered)
        self.assertNotIn("群像占位", filtered)
        # prompt 变短（干扰 traits 被拿掉）
        self.assertLess(len(filtered), len(base))


class TestEscalateGuards(unittest.TestCase):
    """2026-12-06 二审收紧：白名单 / 只补不改 / 证据硬校验 / 批量 1~2。"""

    def _rec(self, speaker="unknown", text="「嗯。」"):
        return {
            "id": "t-p0001-s01",
            "type": "dialogue",
            "text": text,
            "speaker": speaker,
            "review_status": "pending",
        }

    def test_rejects_name_outside_roster(self):
        info = attribute.apply_escalate_item(
            self._rec(), {"speaker": "金发男", "evidence": "pronoun", "speaker_conf": 0.9},
            roster=["比企谷八幡"],
        )
        self.assertFalse(info["applied"])
        self.assertIn("not_in_roster", info["reason"])

    def test_roster_empty_keeps_bare_run(self):
        info = attribute.apply_escalate_item(
            self._rec(), {"speaker": "某人", "evidence": "pronoun", "speaker_conf": 0.9},
            roster=(),
        )
        self.assertTrue(info["applied"])

    def test_never_overrides_known(self):
        info = attribute.apply_escalate_item(
            self._rec(speaker="比企谷八幡"),
            {"speaker": "雪之下雪乃", "evidence": "action", "speaker_conf": 0.99},
            roster=["比企谷八幡", "雪之下雪乃"],
            neighbor_texts=["雪之下雪乃叹了口气。"],
        )
        self.assertFalse(info["applied"])
        self.assertIn("would_override", info["reason"])

    def test_never_erases_known(self):
        info = attribute.apply_escalate_item(
            self._rec(speaker="比企谷八幡"),
            {"speaker": "unknown", "evidence": "none", "speaker_conf": 0.9},
            roster=["比企谷八幡"],
        )
        self.assertFalse(info["applied"])

    def test_label_evidence_must_verify(self):
        bad = attribute.apply_escalate_item(
            self._rec(), {"speaker": "比企谷八幡", "evidence": "label", "speaker_conf": 0.95},
            roster=["比企谷八幡"], neighbor_texts=["……"],
        )
        self.assertFalse(bad["applied"])
        self.assertIn("evidence_failed", bad["reason"])
        ok = attribute.apply_escalate_item(
            self._rec(), {"speaker": "比企谷八幡", "evidence": "label", "speaker_conf": 0.95},
            roster=["比企谷八幡"], neighbor_texts=["比企谷八幡挠了挠头说。"],
        )
        self.assertTrue(ok["applied"])

    def test_batch_size_shrunk(self):
        self.assertLessEqual(attribute.ESCALATE_BATCH_SIZE, 2)

    def test_targets_only_unknown(self):
        known_review = make_rec("a", text="「甲。」", speaker="帕克", needs_review=True)
        unknown = make_rec("b", text="「乙。」")
        targets = attribute.select_escalate_targets([known_review, unknown])
        self.assertEqual(targets, [1])

    def test_continuation_inherited_after_escalate(self):
        r1 = make_rec("a", text="「甲。」")
        r2 = make_rec("b", text="「乙。」")
        r2["continuation"] = True

        class Fake:
            usage = {}

            def complete(self, messages):
                return '[{"id":"a","speaker":"帕克","evidence":"pronoun","speaker_conf":0.9}]'

        attribute.recheck_with_escalate_batched([r1, r2], Fake(), roster=["帕克"])
        self.assertEqual(r1["speaker"], "帕克")
        self.assertEqual(r2["speaker"], "帕克")
        self.assertEqual(r2["speaker_conf"], 1.0)

    def test_window_truncated_at_scene_break(self):
        records = [
            make_rec("a", rtype="narration", text="上一场，帕克在说话。"),
            make_rec("b", rtype="narration", text="次日清晨，阳光照进房间。"),
            make_rec("c", text="「早。」"),
        ]
        msgs = attribute.build_escalate_batch_messages(records, [2], ["帕克"])
        user = msgs[1]["content"]
        self.assertNotIn("上一场", user)
        self.assertNotIn("次日清晨", user)
        self.assertIn("「早。」", user)


class TestThinkingDefault(unittest.TestCase):
    """T1 默认关思考；--thinking / ATTR_ENABLE_THINKING 才打开。"""

    def _cfg(self):
        return attribute.LLMConfig(base_url="http://example.invalid", api_key="k", model="m")

    def test_default_is_disabled(self):
        old = os.environ.pop("ATTR_ENABLE_THINKING", None)
        try:
            self.assertFalse(attribute.ChatClient(self._cfg())._use_thinking())
        finally:
            if old is not None:
                os.environ["ATTR_ENABLE_THINKING"] = old

    def test_explicit_thinking_true(self):
        self.assertTrue(attribute.ChatClient(self._cfg(), thinking=True)._use_thinking())

    def test_env_enables_thinking(self):
        old = os.environ.get("ATTR_ENABLE_THINKING")
        os.environ["ATTR_ENABLE_THINKING"] = "1"
        try:
            self.assertTrue(attribute.ChatClient(self._cfg())._use_thinking())
        finally:
            if old is None:
                os.environ.pop("ATTR_ENABLE_THINKING", None)
            else:
                os.environ["ATTR_ENABLE_THINKING"] = old


if __name__ == "__main__":
    unittest.main(verbosity=2)
