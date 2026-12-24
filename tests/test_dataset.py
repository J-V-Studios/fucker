import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_dataset as builder
import prepare_train as training_views

INTERPRETER = Path(os.environ.get("BRAINFUCK_INTERPRETER", builder.DEFAULT_INTERPRETER))
HAS_TRITIUM = INTERPRETER.is_file() and os.access(INTERPRETER, os.X_OK)


class BrainfuckSyntaxTests(unittest.TestCase):
    def test_accepts_nested_loops(self):
        builder.validate_syntax("++[>++[>+<-]<-]>.")

    def test_rejects_non_brainfuck_text(self):
        with self.assertRaisesRegex(ValueError, "non-Brainfuck"):
            builder.validate_syntax("++ this is not code")

    def test_rejects_unmatched_open_bracket(self):
        with self.assertRaisesRegex(ValueError, "opening bracket"):
            builder.validate_syntax("+[>")

    def test_rejects_unmatched_close_bracket(self):
        with self.assertRaisesRegex(ValueError, "closing bracket"):
            builder.validate_syntax("]+")


@unittest.skipUnless(HAS_TRITIUM, "Tritium is required for execution tests")
class CorpusProgramTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = builder.build_tasks()

    def test_challenge_families_are_wholly_held_out(self):
        challenge = {
            item["family"] for item in self.tasks
            if item["family"] in builder.CHALLENGE_FAMILIES
        }
        regular = {
            item["family"] for item in self.tasks
            if item["family"] not in builder.CHALLENGE_FAMILIES
        }
        self.assertEqual(challenge, set(builder.CHALLENGE_FAMILIES))
        self.assertFalse(challenge & regular)
        self.assertTrue(builder.TRAIN_ONLY_FAMILIES.isdisjoint(challenge))
        self.assertIn("raw_array_sum", challenge)
        self.assertIn("copy_preserve_source", challenge)
        self.assertIn("move_and_clear", challenge)
        self.assertTrue(builder.TRAIN_ONLY_FAMILIES <= {item["family"] for item in self.tasks})

    def test_text_generator_prints_ascii_boundaries(self):
        for value in (0, 1, 10, 32, 65, 127):
            with self.subTest(value=value):
                actual = builder.run_bf(INTERPRETER, builder.print_text(chr(value)), "")
                self.assertEqual(actual, chr(value))

    def test_splits_are_stable_and_stratified(self):
        regular_tasks = [
            item for item in self.tasks
            if item["family"] not in (
                builder.CHALLENGE_FAMILIES | builder.TRAIN_ONLY_FAMILIES
            )
        ]
        first = builder.stratified_splits(regular_tasks)
        second = builder.stratified_splits(regular_tasks)
        self.assertEqual(first, second)
        categories = {item["category"] for item in regular_tasks}
        for category in categories:
            category_items = [item for item in regular_tasks if item["category"] == category]
            assigned = {
                first[(item["category"], item["prompt"])] for item in category_items
            }
            expected = set(builder.SPLITS) if len(category_items) >= 3 else {"train"}
            self.assertEqual(assigned, expected, category)

    def test_fizzbuzz_matches_full_expected_output(self):
        item = next(item for item in self.tasks if "classic FizzBuzz" in item["prompt"])
        record = builder.verify_task(INTERPRETER, item)
        self.assertEqual(len(record["test_cases"]), 1)
        self.assertEqual(record["provenance"]["license"], "CC0-1.0")
        self.assertEqual(len(record["test_cases"][0]["verified_stdout"]), 413)

    def test_modulo_three_handles_full_byte_domain(self):
        item = next(
            item for item in self.tasks
            if "remainder when divided by 3 is 2" in item["prompt"]
        )
        record = builder.verify_task(INTERPRETER, item)
        self.assertEqual(len(record["test_cases"]), 256)

    def test_line_reverse_handles_empty_and_long_lines(self):
        item = next(
            item for item in self.tasks
            if item["category"] == "string-transform"
            and "terminated by line feed" in item["prompt"]
        )
        record = builder.verify_task(INTERPRETER, item)
        outputs = [case["verified_stdout"] for case in record["test_cases"]]
        self.assertEqual(outputs[0], "")
        self.assertEqual(outputs[-1], ("brainfuck" * 8)[::-1])

    def test_factorial_and_fibonacci_examples(self):
        for phrase, expected_cases in (("factorial", 6), ("Fibonacci", 10)):
            item = next(item for item in self.tasks if phrase in item["prompt"])
            with self.subTest(algorithm=phrase):
                record = builder.verify_task(INTERPRETER, item)
                self.assertEqual(len(record["test_cases"]), expected_cases)

    def test_palindrome_handles_nul_and_max_configured_length(self):
        for length in (2, 64):
            item = next(
                item for item in self.tasks
                if f"exactly {length} raw bytes" in item["prompt"]
            )
            with self.subTest(length=length):
                record = builder.verify_task(INTERPRETER, item)
                self.assertEqual(len(record["test_cases"]), 5)
                self.assertEqual(record["test_cases"][0]["verified_stdout"], "1")

    def test_long_array_sum_and_product_folds(self):
        prompts = (
            "exactly 128 raw input bytes",
            "Read 12 raw bytes",
            "After each byte, print the cumulative product",
        )
        for fragment in prompts:
            item = next(item for item in self.tasks if fragment in item["prompt"])
            with self.subTest(task=fragment):
                record = builder.verify_task(INTERPRETER, item)
                self.assertGreaterEqual(len(record["test_cases"]), 4)


class TrainingViewTests(unittest.TestCase):
    def test_balancing_is_deterministic_and_never_oversamples(self):
        records = [
            {
                "family": family,
                "category": family,
                "messages": [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": f"prompt {family} {index}"},
                    {"role": "assistant", "content": "+."},
                ],
            }
            for family, count in (("repeat", 10), ("gcd", 2))
            for index in range(count)
        ]
        first, first_manifest = training_views.prepare(records, 3)
        second, second_manifest = training_views.prepare(records, 3)
        self.assertEqual(first, second)
        self.assertEqual(first_manifest, second_manifest)
        self.assertEqual(first_manifest["selected_records_by_family"], {"gcd": 2, "repeat": 3})

    def test_balancing_rejects_missing_family(self):
        with self.assertRaisesRegex(ValueError, "family label"):
            training_views.prepare([{"messages": []}], 3)

    def test_balancing_rejects_evaluation_only_families(self):
        record = {
            "family": "fixed_length_palindrome",
            "messages": [{"role": "user", "content": "held out"}],
        }
        with self.assertRaisesRegex(ValueError, "leaked into training"):
            training_views.prepare([record], 3)


if __name__ == "__main__":
    unittest.main()
