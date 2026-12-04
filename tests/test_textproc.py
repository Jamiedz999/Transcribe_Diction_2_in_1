"""Unit tests for core.textproc: punctuation cleanup, hotword sanitization, and auto-learning."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from core.textproc import (
    AUTO_SECTION,
    Learner,
    add_hotword_to_file,
    add_replacement_to_file,
    clean_fillers,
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
            ("O'Reilly!", "O'Reilly"),
            ("Claude。\n", "Claude"),
            ("#标题", "标题"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(sanitize_hotword(raw), expected)

    def test_sanitize_hotword_rejects_empty_punct_only_and_multiline(self) -> None:
        for raw in ("", "   ", "，。！？", "...?!", "foo\nbar", "a\rb"):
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
            path.write_text("Qwen，\n", encoding="utf-8")

            self.assertFalse(add_hotword_to_file(path, "qwen"))
            self.assertEqual(parse_hotwords(path.read_text(encoding="utf-8").splitlines()), ["Qwen，"])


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

            self.assertFalse(learner.observe("克劳德", "Claude"))
            self.assertFalse(hotwords.exists())
            self.assertFalse(replacements.exists())

            # Different wrong form for the same target word -> promotes hotword, not replacement.
            self.assertTrue(learner.observe("Cloud", "Claude"))
            self.assertEqual(parse_hotwords(hotwords.read_text(encoding="utf-8").splitlines()), ["Claude"])
            self.assertFalse(replacements.exists())

            # Repeating the first exact pair promotes the replacement rule without duplicating hotword.
            self.assertTrue(learner.observe("克劳德", "Claude"))
            self.assertEqual(parse_hotwords(hotwords.read_text(encoding="utf-8").splitlines()), ["Claude"])
            self.assertEqual(
                parse_replacements(replacements.read_text(encoding="utf-8").splitlines()),
                [("克劳德", "Claude")],
            )

            # Further repeats are idempotent.
            self.assertFalse(learner.observe("克劳德", "Claude"))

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

            self.assertFalse(learner.observe("clod，", "claude。"))
            self.assertTrue(learner.observe("cloud!", "Claude！"))
            self.assertEqual(parse_hotwords(hotwords.read_text(encoding="utf-8").splitlines()), ["Claude"])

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
                            "克劳德\tClaude": {
                                "wrong": "克劳德",
                                "right": "Claude",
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
            self.assertTrue(learner.observe("Cloud", "Claude"))
            self.assertEqual(parse_hotwords(hotwords.read_text(encoding="utf-8").splitlines()), ["Claude"])

            # Reload from disk and verify already-promoted target doesn't re-promote.
            reloaded, _, _, _ = self._make_learner(root)
            self.assertFalse(reloaded.observe("Clawd", "Claude"))


if __name__ == "__main__":
    unittest.main()
