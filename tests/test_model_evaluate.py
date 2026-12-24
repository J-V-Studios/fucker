import importlib.util
import unittest
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "model" / "evaluate.py"
spec = importlib.util.spec_from_file_location("model_evaluate", PATH)
evaluate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate)


class InterpreterTests(unittest.TestCase):
    def test_echo_and_binary(self):
        self.assertEqual(evaluate.fallback_bf(",.,.", "\0\xff"), "\0\xff")

    def test_zero_skips_loop(self):
        self.assertEqual(evaluate.fallback_bf("[+].", ""), "\0")

    def test_timeout_and_invalid_brackets(self):
        with self.assertRaises(TimeoutError):
            evaluate.fallback_bf("+[]", "", max_steps=100)
        with self.assertRaises(ValueError):
            evaluate.fallback_bf("[", "")

    def test_pointer_bounds(self):
        with self.assertRaises(ValueError):
            evaluate.fallback_bf("<", "")

    def test_extraction_does_not_execute_punctuation_from_prose(self):
        self.assertEqual(evaluate.extract_brainfuck("Here is code: +++."), "")
        self.assertEqual(evaluate.extract_brainfuck("```brainfuck\n+++.\n```"), "+++.")

    def test_selection_covers_categories_and_is_repeatable(self):
        rows = [
            {"category": category, "messages": [{}, {"content": str(i)}]}
            for category in ("a", "b", "c") for i in range(10)
        ]
        chosen = evaluate.select_records(rows, 6, 2026)
        self.assertEqual(chosen, evaluate.select_records(rows, 6, 2026))
        self.assertEqual({r["category"] for r in chosen}, {"a", "b", "c"})


if __name__ == "__main__":
    unittest.main()
