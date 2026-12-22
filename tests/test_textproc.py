"""Unit tests for core.textproc: punctuation cleanup, hotword sanitization, and auto-learning."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from core.textproc import (
    AUTO_SECTION,
    DEFAULT_AUTO_HOTWORD_IDLE_DAYS,
    DEFAULT_MAX_ASR_HOTWORDS,
    DEFAULT_QWEN_MODEL,
    Learner,
    add_hotword_to_file,
    add_replacement_to_file,
    cap_asr_hotwords,
    clean_fillers,
    default_config_dir,
    extract_corrections,
    format_hotwords,
    is_fast_track_hotword,
    is_safe_hard_replacement,
    load_auto_hotwords_file,
    load_hotwords_file,
    load_replacements_file,
    merge_hotwords,
    normalize_chinese_numbers,
    parse_hotwords,
    parse_replacements,
    sanitize_hotword,
)


class TestCleanFillersPunctuation(unittest.TestCase):
    def test_chinese_filler_after_sentence_end_leaves_no_stray_comma(self) -> None:
        cases = [
            ("真的吗？嗯，我看看。", "真的吗？我看看。"),
            ("好的。嗯，我们明天见。", "好的。我们明天见。"),
            ("太棒了！呃，开始吧。", "太棒了！开始吧。"),
            ("真的吗？嗯，呃，我看看。", "真的吗？我看看。"),
            ("好的。啊，明白了。", "好的。明白了。"),
            ("注意：嗯，第一点；呃，第二点。", "注意：第一点；第二点。"),
            ("好的。嗯。继续吧。", "好的。继续吧。"),
            ("好的，嗯？真的吗", "好的？真的吗"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(clean_fillers(raw), expected)

    def test_english_filler_after_sentence_end_leaves_no_stray_punctuation(self) -> None:
        cases = [
            ("Really? Um, let me check.", "Really? let me check."),
            ("Done. Uh, next step.", "Done. next step."),
            ("Wait! Er, what happened?", "Wait! what happened?"),
            ("Hello. Uh. Next.", "Hello. Next."),
            ("Really? Um, um. Next.", "Really? Next."),
            ("Really? Um,", "Really?"),
            ("Hello, um, world.", "Hello, world."),
            ("Um, so it works.", "So it works."),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(clean_fillers(raw), expected)

    def test_legitimate_punctuation_and_words_preserved(self) -> None:
        cases = [
            ("Wait... really?", "Wait... really?"),
            ("What?! Really?!", "What?! Really?!"),
            ("真的吗？！", "真的吗？！"),
            ("Use e.g., Python.", "Use e.g., Python."),
            ("今天额外吃饭啊。", "今天额外吃饭啊。"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(clean_fillers(raw), expected)


class TestHotwordSanitization(unittest.TestCase):
    def test_sanitize_hotword_strips_edges_and_keeps_internal_chars(self) -> None:
        cases = [
            ("  Claude。 ", "Claude"),
            ("「千问」，", "千问"),
            ('"Qwen3-ASR"!', "Qwen3-ASR"),
            ("`FastAPI`,", "FastAPI"),
            ("《三体》？", "三体"),
            ("(PyTorch);", "PyTorch"),
            ("Node.js.", "Node.js"),
            ("C++.", "C++"),
            ("C#.", "C#"),
            ("cursor？", "cursor"),
            ("O'Reilly!", "O'Reilly"),
            ("Claude。\n", "Claude"),
            ("#标题", "标题"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(sanitize_hotword(raw), expected)

    def test_sanitize_hotword_rejects_empty_punct_only_dirty_internal_and_multiline(self) -> None:
        for raw in ("", "   ", "，。！？", "...?!", "12345", "cursor？你在吗", "foo, bar", "foo\nbar", "a\rb"):
            with self.subTest(raw=raw):
                self.assertEqual(sanitize_hotword(raw), "")

    def test_add_hotword_to_file_sanitizes_and_deduplicates_case_insensitively(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hotwords.txt"
            path.write_text("# comment\nExistingTerm\n", encoding="utf-8")

            self.assertTrue(add_hotword_to_file(path, "  Claude。 "))
            self.assertFalse(add_hotword_to_file(path, "claude"))
            self.assertFalse(add_hotword_to_file(path, "CLAUDE!"))
            self.assertFalse(add_hotword_to_file(path, "existingterm"))
            self.assertFalse(add_hotword_to_file(path, "，。！？"))
            self.assertFalse(add_hotword_to_file(path, "line1\nline2"))

            content = path.read_text(encoding="utf-8")
            self.assertIn(AUTO_SECTION, content)
            self.assertEqual(parse_hotwords(content.splitlines()), ["ExistingTerm", "Claude"])

    def test_add_hotword_deduplicates_against_unsanitized_existing_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hotwords.txt"
            path.write_text("Qwen，\ncursor？\nCURSOR\n", encoding="utf-8")

            self.assertFalse(add_hotword_to_file(path, "qwen"))
            self.assertFalse(add_hotword_to_file(path, "Cursor!"))
            self.assertEqual(parse_hotwords(path.read_text(encoding="utf-8").splitlines()), ["Qwen", "cursor"])


class TestLearnerPromotion(unittest.TestCase):
    def _make_learner(
        self,
        root: Path,
        promote_at: int = 2,
    ) -> tuple[Learner, Path, Path, Path]:
        learned_file = root / "learned.json"
        hotwords_file = root / "hotwords.txt"
        replacements_file = root / "replacements.txt"
        learner = Learner(
            learned_file=learned_file,
            on_promote_hotword=lambda term: add_hotword_to_file(hotwords_file, term),
            on_promote_replacement=lambda w, r: add_replacement_to_file(replacements_file, w, r),
            promote_at=promote_at,
        )
        return learner, learned_file, hotwords_file, replacements_file

    def test_promotes_hotword_across_different_misrecognitions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            learner, _, hotwords, replacements = self._make_learner(Path(tmp))

            # Chinese terms stay at 2 corrections across different misrecognitions for hotword promotion.
            self.assertFalse(learner.observe("签问", "千问"))
            self.assertFalse(hotwords.exists())
            self.assertFalse(replacements.exists())

            # Different wrong form for the same Chinese target -> promotes hotword, not replacement.
            self.assertTrue(learner.observe("前文", "千问"))
            self.assertEqual(parse_hotwords(hotwords.read_text(encoding="utf-8").splitlines()), ["千问"])
            self.assertFalse(replacements.exists())

            # Repeating the first exact pair promotes the replacement rule without duplicating hotword.
            self.assertTrue(learner.observe("签问", "千问"))
            self.assertEqual(parse_hotwords(hotwords.read_text(encoding="utf-8").splitlines()), ["千问"])
            self.assertEqual(
                parse_replacements(replacements.read_text(encoding="utf-8").splitlines()),
                [("签问", "千问")],
            )

            # Further repeats are idempotent.
            self.assertFalse(learner.observe("签问", "千问"))

    def test_english_proper_noun_fast_tracks_hotword_on_first_fix_while_replacement_stays_two(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            learner, _, hotwords, replacements = self._make_learner(Path(tmp))

            # Qualifying English/technical proper nouns promote to hotwords on 1st correction.
            for wrong, right in (
                ("agent md", "agents.md"),
                ("迪飞", "dify"),
                ("built in", "built-in"),
                ("agent tick", "agentic"),
                ("克劳德", "Claude"),
            ):
                with self.subTest(wrong=wrong, right=right):
                    self.assertTrue(is_fast_track_hotword(right))
                    self.assertTrue(learner.observe(wrong, right))

            self.assertEqual(
                parse_hotwords(hotwords.read_text(encoding="utf-8").splitlines()),
                ["agents.md", "dify", "built-in", "agentic", "Claude"],
            )
            # Hard replacement rules MUST NOT be promoted after just 1 observation.
            self.assertFalse(replacements.exists())

            # Second observation of the same safe pair promotes the hard replacement rule.
            self.assertTrue(learner.observe("克劳德", "Claude"))
            self.assertEqual(
                parse_replacements(replacements.read_text(encoding="utf-8").splitlines()),
                [("克劳德", "Claude")],
            )

    def test_high_risk_short_words_blocked_from_hard_replacement_but_kept_as_soft_hints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            learner, _, hotwords, replacements = self._make_learner(Path(tmp))

            # Verify guard directly
            for risky_wrong, right in (
                ("can", "cannot"),
                ("bit", "built-in"),
                ("码", "麻"),
                ("a", "AI"),
                ("the", "they"),
                ("from", "form"),
            ):
                with self.subTest(wrong=risky_wrong, right=right):
                    self.assertFalse(is_safe_hard_replacement(risky_wrong, right))

            # Even after 2+ observations, "can => cannot" and "bit => built-in" NEVER become hard replacements.
            self.assertFalse(learner.observe("can", "cannot"))
            self.assertFalse(learner.observe("can", "cannot"))
            self.assertTrue(learner.observe("bit", "built-in"))  # built-in fast-tracks hotword at 1x
            self.assertFalse(learner.observe("bit", "built-in"))  # hard replacement for "bit" is blocked!

            self.assertFalse(replacements.exists())
            self.assertEqual(parse_hotwords(hotwords.read_text(encoding="utf-8").splitlines()), ["built-in"])

            # Both unpromoted/blocked pairs remain available as cloud LLM soft reference hints!
            hints = learner.get_soft_correction_hints()
            self.assertIn(("can", "cannot"), hints)
            self.assertIn(("bit", "built-in"), hints)

            # Common non-stopword dev words (e.g. "string") do NOT fast-track at 1x,
            # but CAN still become hotwords after 2 corrections (never hard-replaced if wrong is risky).
            self.assertFalse(learner.observe("str", "string"))
            self.assertTrue(learner.observe("str", "string"))
            self.assertIn("string", parse_hotwords(hotwords.read_text(encoding="utf-8").splitlines()))
            self.assertFalse(replacements.exists())

    def test_extract_corrections_preserves_technical_compound_edits_like_built_in(self) -> None:
        import importlib.util as _iu
        if _iu.find_spec("pypinyin") is None:
            self.skipTest("pypinyin required")
        self.assertEqual(
            extract_corrections("这个 built in 功能很好用", "这个 built-in 功能很好用"),
            [("built in", "built-in")],
        )
        # Ordinary punctuation edits are still ignored.
        self.assertEqual(extract_corrections("你好，世界", "你好！世界"), [])

    def test_exact_pair_twice_promotes_both_hotword_and_replacement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            learner, _, hotwords, replacements = self._make_learner(Path(tmp))

            self.assertFalse(learner.observe("签问", "千问"))
            self.assertTrue(learner.observe("签问", "千问"))
            self.assertEqual(parse_hotwords(hotwords.read_text(encoding="utf-8").splitlines()), ["千问"])
            self.assertEqual(
                parse_replacements(replacements.read_text(encoding="utf-8").splitlines()),
                [("签问", "千问")],
            )

    def test_sanitizes_and_aggregates_case_insensitively(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            learner, _, hotwords, _ = self._make_learner(Path(tmp))

            self.assertTrue(learner.observe("clod，", "claude。"))
            self.assertFalse(learner.observe("cloud!", "Claude！"))
            self.assertEqual(parse_hotwords(hotwords.read_text(encoding="utf-8").splitlines()), ["claude"])

    def test_skips_invalid_and_already_existing_hotwords(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hotwords = root / "hotwords.txt"
            hotwords.write_text("Claude\n", encoding="utf-8")
            learner, _, _, replacements = self._make_learner(root)

            # Punctuation-only diff or empty target is ignored.
            self.assertFalse(learner.observe("Claude。", "Claude"))
            self.assertFalse(learner.observe("克劳德", "，。"))

            # Target reaches threshold, but "Claude" already exists case-insensitively.
            self.assertFalse(learner.observe("克劳德", "claude"))
            self.assertFalse(learner.observe("Cloud", "CLAUDE"))
            self.assertEqual(parse_hotwords(hotwords.read_text(encoding="utf-8").splitlines()), ["Claude"])
            self.assertFalse(replacements.exists())

    def test_hydrates_targets_from_legacy_learned_json_and_persists_across_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            learned_file = root / "learned.json"
            learned_file.write_text(
                json.dumps(
                    {
                        "candidates": {
                            "签问\t千问": {
                                "wrong": "签问",
                                "right": "千问",
                                "count": 1,
                                "last_seen": "2026-12-01 10:00:00",
                            }
                        }
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            learner, _, hotwords, _ = self._make_learner(root)
            self.assertTrue(learner.observe("前文", "千问"))
            self.assertEqual(parse_hotwords(hotwords.read_text(encoding="utf-8").splitlines()), ["千问"])

            # Reload from disk and verify already-promoted target doesn't re-promote.
            reloaded, _, _, _ = self._make_learner(root)
            self.assertFalse(reloaded.observe("浅吻", "千问"))


class TestSoftHintsAutoHotwordPruningAndAsrCap(unittest.TestCase):
    def test_soft_correction_hints_respect_recency_limit_and_exclude_promoted_pairs(self) -> None:
        now = [1_700_000_000.0]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hotwords = root / "hotwords.txt"
            replacements = root / "replacements.txt"
            learner = Learner(
                root / "learned.json",
                on_promote_hotword=lambda t: add_hotword_to_file(hotwords, t),
                on_promote_replacement=lambda w, r: add_replacement_to_file(replacements, w, r),
                hotwords_file=hotwords,
                now_fn=lambda: now[0],
            )

            # Old expired entry (>30 days ago)
            learner.observe("老错词", "老正词")
            now[0] += 35 * 86400

            # Promoted replacement pair (should NOT appear in soft hints)
            learner.observe("签问", "千问")
            learner.observe("签问", "千问")

            # Recent unpromoted entries
            now[0] += 10
            learner.observe("全码", "全麻")
            now[0] += 10
            learner.observe("迪飞", "dify")  # hotword promoted at 1x, pair still unpromoted -> included!
            now[0] += 10
            learner.observe("can", "cannot")  # blocked from hard replacement -> included!

            hints = learner.get_soft_correction_hints(max_items=2, max_age_days=30)
            self.assertEqual(hints, [("can", "cannot"), ("迪飞", "dify")])

            all_hints = learner.get_soft_correction_hints(max_items=10, max_age_days=30)
            self.assertEqual(all_hints, [("can", "cannot"), ("迪飞", "dify"), ("全码", "全麻")])
            self.assertNotIn(("老错词", "老正词"), all_hints)
            self.assertNotIn(("签问", "千问"), all_hints)

    def test_auto_hotword_hit_tracking_and_30_day_pruning_never_touches_manual_section(self) -> None:
        now = [1_750_000_000.0]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hotwords = root / "hotwords.txt"
            replacements = root / "replacements.txt"
            manual_header = (
                "# 手动注释：绝对不能被改动\n"
                "# ===== 我的常用词（自己补充）=====\n"
                "MyManualTerm\n"
                "手动老词\n"
                "\n"
                f"{AUTO_SECTION}\n"
            )
            hotwords.write_text(
                manual_header + "cursor？\nStaleAutoTerm\nActiveAutoTerm\nMyManualTerm\n",
                encoding="utf-8",
            )

            learner = Learner(
                root / "learned.json",
                on_promote_hotword=lambda t: add_hotword_to_file(hotwords, t),
                on_promote_replacement=lambda w, r: add_replacement_to_file(replacements, w, r),
                hotwords_file=hotwords,
                now_fn=lambda: now[0],
            )

            # Day 0: first prune cleans dirty punctuation & manual duplicates in auto section,
            # grants pre-existing auto terms a 30-day grace window, and keeps manual section intact.
            pruned_day0 = learner.prune_stale_auto_hotwords(max_idle_days=DEFAULT_AUTO_HOTWORD_IDLE_DAYS)
            self.assertEqual(pruned_day0, [])
            self.assertEqual(load_auto_hotwords_file(hotwords), ["cursor", "StaleAutoTerm", "ActiveAutoTerm"])

            # Also add an explicit Fn+Shift manual hotkey term into auto section -> MUST NOT be auto-pruned!
            self.assertTrue(add_hotword_to_file(hotwords, "UserPinnedTerm"))
            learner.record_auto_hotword_added("UserPinnedTerm", source="manual_hotkey")

            # Add an auto-learned Chinese term -> verify after 30-day prune it requires 2 fresh fixes to re-promote!
            learner.observe("全码", "全麻")
            learner.observe("全码", "全麻")
            self.assertIn("全麻", load_auto_hotwords_file(hotwords))

            # Day 15: ActiveAutoTerm is hit in real dictation; cursor is re-learned.
            now[0] += 15 * 86400
            hits = learner.record_hotword_hits("今天用了 ActiveAutoTerm 跑实验，还提到 MyManualTerm")
            self.assertEqual(hits, ["ActiveAutoTerm"])
            # Manual terms are NEVER tracked in auto_hotwords.
            self.assertNotIn("mymanualterm", learner.data["auto_hotwords"])

            learner.observe("可瑟", "cursor")

            # Day 31: StaleAutoTerm and 全麻 have been unhit for 31 days (>30) -> pruned!
            # ActiveAutoTerm, cursor, and Fn+Shift UserPinnedTerm -> retained!
            now[0] += 16 * 86400
            pruned_day31 = learner.prune_stale_auto_hotwords(max_idle_days=30)
            self.assertEqual(pruned_day31, ["StaleAutoTerm", "全麻"])

            content = hotwords.read_text(encoding="utf-8")
            # Manual section & comments MUST be preserved byte-for-byte!
            self.assertTrue(content.startswith(manual_header))
            self.assertEqual(load_auto_hotwords_file(hotwords), ["cursor", "ActiveAutoTerm", "UserPinnedTerm"])
            self.assertIn("MyManualTerm", parse_hotwords(content.splitlines()))
            self.assertIn("手动老词", parse_hotwords(content.splitlines()))
            self.assertIn("staleautoterm", learner.data["archived_hotwords"])

            # Pruned English fast-track term re-promotes in 1 fix; pruned Chinese term requires 2 fresh fixes!
            self.assertTrue(learner.observe("思呆欧", "StaleAutoTerm"))
            self.assertIn("StaleAutoTerm", load_auto_hotwords_file(hotwords))
            self.assertFalse(learner.observe("权码", "全麻"))
            self.assertTrue(learner.observe("权码", "全麻"))
            self.assertIn("全麻", load_auto_hotwords_file(hotwords))

    def test_default_hotwords_template_slimmed_and_asr_hotword_cap_enforced(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        template_terms = load_hotwords_file(repo_root / "config" / "hotwords.example.txt")
        template_lower = {t.casefold() for t in template_terms}
        for mainstream in ("ai", "iphone", "macbook", "chatgpt", "openai"):
            self.assertNotIn(mainstream, template_lower)
        self.assertGreaterEqual(len(template_terms), 10)
        self.assertLessEqual(len(template_terms), DEFAULT_MAX_ASR_HOTWORDS)

        # ASR cap enforces max_total while guaranteeing dynamic on-screen hotwords are never starved.
        static = [f"StaticTerm{i}" for i in range(120)]
        dynamic = ["ScreenTermA", "StaticTerm5", "ScreenTermB"]
        capped = cap_asr_hotwords(static, dynamic, max_total=DEFAULT_MAX_ASR_HOTWORDS)
        self.assertEqual(len(capped), DEFAULT_MAX_ASR_HOTWORDS)
        self.assertIn("ScreenTermA", capped)
        self.assertIn("ScreenTermB", capped)
        self.assertIn("StaticTerm5", capped)
        self.assertEqual(len({t.casefold() for t in capped}), len(capped))


class TestSharedConfigAndHotwordMerge(unittest.TestCase):
    def test_default_qwen_model_matches_8bit_variant(self) -> None:
        self.assertEqual(DEFAULT_QWEN_MODEL, "moona3k/mlx-qwen3-asr-1.7b-8bit")

    def test_load_shared_config_files_reads_home_config_and_handles_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp)
            cfg = fake_home / ".config" / "qwen-dictation"
            with mock.patch.dict(os.environ, {"HOME": str(fake_home)}):
                self.assertEqual(default_config_dir(), cfg)
                self.assertEqual(load_hotwords_file(), [])
                self.assertEqual(load_replacements_file(), [])

                cfg.mkdir(parents=True)
                (cfg / "hotwords.txt").write_text(
                    "# comment\nClaude Code\n千问\n",
                    encoding="utf-8",
                )
                (cfg / "replacements.txt").write_text(
                    "# comment\n克劳德 => Claude\n",
                    encoding="utf-8",
                )

                self.assertEqual(load_hotwords_file(), ["Claude Code", "千问"])
                self.assertEqual(load_replacements_file(), [("克劳德", "Claude")])

    def test_merge_hotwords_deduplicates_case_insensitively_and_preserves_multiword_terms(self) -> None:
        global_terms = ["Claude Code", "Qwen", "千问"]

        # Comma-separated context preserves multi-word phrases and drops duplicates
        merged_csv = merge_hotwords(global_terms, "qwen, AI Agent, claude code，MCP")
        self.assertEqual(merged_csv, ["Claude Code", "Qwen", "千问", "AI Agent", "MCP"])
        self.assertEqual(format_hotwords(merged_csv), "Claude Code, Qwen, 千问, AI Agent, MCP")

        # Space-separated context splits terms and deduplicates without breaking known multi-word terms
        merged_space = merge_hotwords(global_terms, "claude code QWEN OpenAI 术语A")
        self.assertEqual(merged_space, ["Claude Code", "Qwen", "千问", "OpenAI", "术语A"])

        # Empty or global-only cases
        self.assertEqual(merge_hotwords([], "  OpenAI,  claude! "), ["OpenAI", "claude"])
        self.assertEqual(merge_hotwords([], None), [])
        self.assertEqual(format_hotwords([]), "")


class TestNormalizeChineseNumbers(unittest.TestCase):
    def test_compound_integers_under_yi_convert_to_arabic_digits(self) -> None:
        cases = [
            ("十五", "15"),
            ("二十", "20"),
            ("二十三", "23"),
            ("九十九", "99"),
            ("一百", "100"),
            ("一百零五", "105"),
            ("一百一十", "110"),
            ("一百五", "150"),
            ("一百五十二", "152"),
            ("三百二十七", "327"),
            ("两百", "200"),
            ("两千零八", "2008"),
            ("两千零八十", "2080"),
            ("两千五", "2500"),
            ("一千二百三十四", "1234"),
            ("一万", "10000"),
            ("三万五千", "35000"),
            ("三万五", "35000"),
            ("三万零八", "30008"),
            ("十万", "100000"),
            ("二十三万四千五百六十七", "234567"),
            ("一百万", "1000000"),
            ("一共有三百二十七条记录", "一共有327条记录"),
            ("大约两千零八元", "大约2008元"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_chinese_numbers(raw), expected)

    def test_decimals_percentages_years_ordinals_and_large_magnitudes(self) -> None:
        cases = [
            # Decimals
            ("三点一四", "3.14"),
            ("零点五", "0.5"),
            ("零点零八", "0.08"),
            ("两点五", "2.5"),
            ("十五点二五", "15.25"),
            ("一百零二点三四", "102.34"),
            ("圆周率大约是三点一四一五九", "圆周率大约是3.14159"),
            # Percentages
            ("百分之十五", "15%"),
            ("百分之五", "5%"),
            ("百分之零点五", "0.5%"),
            ("百分之三点一四", "3.14%"),
            ("百分之百", "100%"),
            ("百分之一百二十", "120%"),
            ("同比增长百分之十二点五", "同比增长12.5%"),
            # Spoken four-digit years
            ("二零二六年", "2026年"),
            ("二〇二五年", "2025年"),
            ("一九九八年", "1998年"),
            ("计划在二零二六年发布", "计划在2026年发布"),
            # Ordinals
            ("第一", "第1"),
            ("第三", "第3"),
            ("第十", "第10"),
            ("第十五", "第15"),
            ("第一百零二", "第102"),
            ("请看第十五页", "请看第15页"),
            # Large round magnitudes (hybrid for 亿 or explicit decimal 万/亿)
            ("三点五万", "3.5万"),
            ("十二点八万", "12.8万"),
            ("零点五万", "0.5万"),
            ("两亿", "2亿"),
            ("一亿", "1亿"),
            ("十亿", "10亿"),
            ("十五亿", "15亿"),
            ("三点五亿", "3.5亿"),
            ("一点二五亿", "1.25亿"),
            ("两亿五千万", "2.5亿"),
            ("两亿五", "2.5亿"),
            ("一亿两千五百万", "1.25亿"),
            ("一亿零五", "100000005"),
            ("预算大概三点五万元，营收目标两亿", "预算大概3.5万元，营收目标2亿"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_chinese_numbers(raw), expected)

    def test_conservative_single_digit_units_and_prose_preservation(self) -> None:
        convert_cases = [
            ("五分钟", "5分钟"),
            ("十分钟", "10分钟"),
            ("三天", "3天"),
            ("八块", "8块"),
            ("八块钱", "8块钱"),
            ("两小时", "2小时"),
            ("五秒", "5秒"),
            ("三秒钟", "3秒钟"),
            ("三米", "3米"),
            ("五公斤", "5公斤"),
            ("三倍", "3倍"),
            ("两倍", "2倍"),
            ("八折", "8折"),
            ("五岁", "5岁"),
            ("五楼", "5楼"),
            ("三页", "3页"),
            ("三月", "3月"),
            ("三个月", "3个月"),
            ("五年", "5年"),
            ("五号", "5号"),
            ("八GB", "8GB"),
            ("三点半", "3点半"),
            ("八点钟", "8点钟"),
            ("零度", "0度"),
            ("两点五十出发", "2点50出发"),
            ("每周三天", "每周3天"),
            ("请等五分钟再试，大概需要三天，预算八块", "请等5分钟再试，大概需要3天，预算8块"),
            ("一共一百两银子", "一共100两银子"),
        ]
        for raw, expected in convert_cases:
            with self.subTest(convert=raw):
                self.assertEqual(normalize_chinese_numbers(raw), expected)

        preserve_cases = [
            "一个人",
            "看一下",
            "一会儿",
            "周三",
            "星期五",
            "礼拜天",
            "两三天",
            "四五分钟",
            "七八块",
            "一两年",
            "两三个月",
            "有一点问题",
            "买了一本书",
            "再问一次",
            "十两银子",
            "每周三开会",
            "初三毕业",
            "一块儿去吃饭",
            "有一天我想到这件事",
            "解这个二元一次方程",
        ]
        for raw in preserve_cases:
            with self.subTest(preserve=raw):
                self.assertEqual(normalize_chinese_numbers(raw), raw)

    def test_idioms_and_non_numeric_words_protected_without_breaking_real_numbers(self) -> None:
        protected_cases = [
            "十分",
            "十分感谢",
            "这件事十分重要",
            "万一",
            "万一下雨怎么办",
            "一般",
            "一般来说",
            "一定",
            "一定要注意",
            "一直",
            "我一直在看",
            "一下",
            "帮我看一下",
            "一心一意",
            "十全十美",
            "千方百计",
            "五花八门",
            "二手",
            "买了一台二手电脑",
            "三明治",
            "早饭吃了三明治",
            "五十步笑百步",
            "十万火急",
            "三百六十行",
            "七十二变",
            "三十六计",
            "十有八九",
            "十二分感谢",
            "半斤八两",
            "一五一十",
            "成千上万",
            "千万别忘了",
            "百姓生活",
            "百科全书",
            "四周很安静",
            "第一时间通知我",
            "世界五百强企业",
            "双十一活动",
            "一举两得",
            "三心二意",
            "四面八方",
            "九牛一毛",
            "万无一失",
            "百发百中",
            "三天打鱼两天晒网",
        ]
        for raw in protected_cases:
            with self.subTest(protected=raw):
                self.assertEqual(normalize_chinese_numbers(raw), raw)

        # Tricky overlap: idiom substrings inside real compound numbers must NOT break conversion
        overlap_cases = [
            ("一万一千", "11000"),
            ("三万一千", "31000"),
            ("跳了二十一下", "跳了21下"),
            ("考了九十分", "考了90分"),
            ("等了三十分钟", "等了30分钟"),
            ("只要十分钟", "只要10分钟"),
            ("来了二十一个人", "来了21个人"),
            ("十分感谢，等五分钟再测一百五十二次", "十分感谢，等5分钟再测152次"),
        ]
        for raw, expected in overlap_cases:
            with self.subTest(overlap=raw):
                self.assertEqual(normalize_chinese_numbers(raw), expected)

    def test_edge_cases_malformed_inputs_and_arabic_boundaries(self) -> None:
        cases = [
            ("", ""),
            ("今天天气真好", "今天天气真好"),
            ("GPT-4 已经处理了 152 条记录", "GPT-4 已经处理了 152 条记录"),
            ("2026年三月", "2026年3月"),
            ("v2五分钟", "v2五分钟"),
            ("2十五", "2十五"),
            ("重点十分突出", "重点十分突出"),
            ("三点十分", "三点十分"),
            ("三点十五开会", "3点15开会"),
            ("百分之零", "0%"),
            ("百分之二十五点五", "25.5%"),
            ("百分之两十", "百分之两十"),
            ("第零", "第零"),
            ("第一二章", "第一二章"),
            ("一千零一十", "1010"),
            ("一万零一十", "10010"),
            ("一万零一百", "10100"),
            ("三万零八十", "30080"),
            ("十万八千里", "十万八千里"),
            ("十万元", "100000元"),
            ("十二分钟", "12分钟"),
            ("两个方案", "两个方案"),
            ("五分熟", "五分熟"),
            # Review regressions: protected words adjacent to 点/compound/ordinal without punctuation
            ("这一点一定要注意", "这一点一定要注意"),
            ("这一点一般人不知道", "这一点一般人不知道"),
            ("这一点一直没变", "这一点一直没变"),
            ("八点一刻", "八点一刻"),
            ("三点一线", "三点一线"),
            ("一点一点", "一点一点"),
            ("考了一百一般人做不到", "考了100一般人做不到"),
            ("花了二十万一定值得", "花了200000一定值得"),
            ("第一十分重要", "第1十分重要"),
            ("第三千万别忘了", "第3千万别忘了"),
            ("第一一定要看", "第1一定要看"),
            ("一百一十分", "110分"),
            ("三千万美元", "30000000美元"),
            # Review regressions: weekdays before 天气/天黑 vs 每周三天
            ("星期一天气很好", "星期一天气很好"),
            ("周一天气很好", "周一天气很好"),
            ("周二天黑得早", "周二天黑得早"),
            ("每周一天气都好", "每周一天气都好"),
            # Review regressions: malformed trailing 零 after 百/万/亿 stays unchanged
            ("一百零", "一百零"),
            ("一万零", "一万零"),
            ("一亿零", "一亿零"),
            # Review regressions: conservative single-digit unit exclusions in prose/code
            ("一块去吃饭", "一块去吃饭"),
            ("这一块有问题", "这一块有问题"),
            ("哪一天有空", "哪一天有空"),
            ("三元运算符", "三元运算符"),
            ("一波三折", "一波三折"),
            ("梅开二度", "梅开二度"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_chinese_numbers(raw), expected)


if __name__ == "__main__":
    unittest.main()
