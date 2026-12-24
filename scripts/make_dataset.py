#!/usr/bin/env python3
"""Build a deterministic, execution-verified Brainfuck training corpus."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INTERPRETER = Path("/tmp/brainfuck-tools/tritium/bfi.out")
SYSTEM_PROMPT = (
    "You are Fucker, an expert Brainfuck programmer. Respond only with valid "
    "Brainfuck code unless the user explicitly requests an explanation."
)
BF_COMMANDS = set("><+-.,[]")
TIMEOUT_SECONDS = 5
SPLITS = ("train", "validation", "test")
CHALLENGE_SPLIT = "challenge"
OUTPUT_SPLITS = SPLITS + (CHALLENGE_SPLIT,)
CHALLENGE_FAMILIES = frozenset({
    "fixed_length_palindrome",
    "raw_product_fold",
    "reverse_line",
    "raw_array_sum",
    "raw_array_prefix_sum",
    "copy_preserve_source",
    "move_and_clear",
})
TRAIN_ONLY_FAMILIES = frozenset({
    "factorial", "fibonacci", "fizzbuzz_1_100", "raw_byte_equality_general",
    "parse_two_ascii_digits", "line_length_raw_byte", "ascii_digit_pair_sum",
    "ascii_digit_pair_product", "ascii_digit_pair_difference",
})


def set_output_cell(value: int) -> str:
    """Set cell 1 to an ASCII value, starting with the pointer at cell 0."""
    if not 0 <= value <= 127:
        raise ValueError(f"Output value must be ASCII: {value}")

    # Compare direct increments with small-counter multiplication patterns.
    candidates = [">" + "+" * value]
    for counter in range(2, min(16, value) + 1):
        quotient, remainder = divmod(value, counter)
        if quotient:
            candidates.append(
                "+" * counter
                + "[>"
                + "+" * quotient
                + "<-]>"
                + "+" * remainder
            )
    return min(candidates, key=len)


def print_text(text: str) -> str:
    """Print ASCII text, reusing the output cell between characters."""
    if not text:
        return ""
    first = ord(text[0])
    code = [set_output_cell(first), "."]
    current = first
    for char in text[1:]:
        value = ord(char)
        if value > 127:
            raise ValueError(f"Seed output must be ASCII: {char!r}")
        delta = value - current
        code.append("+" * delta if delta >= 0 else "-" * -delta)
        code.append(".")
        current = value
    return "".join(code)


def make_palindrome_program(length: int) -> str:
    """Compare mirrored raw-byte cells and print ASCII 1/0 for palindrome status."""
    if length < 2:
        raise ValueError("Palindrome program requires at least two input bytes")
    code = "," + ">," * (length - 1) + ">+<"
    pointer = length - 1
    for left in range(length // 2):
        right = length - 1 - left
        distance = right - left
        code += (">" if right > pointer else "<") * abs(right - pointer)
        code += "[-" + "<" * distance + "-" + ">" * distance + "]"
        code += "<" * distance
        pointer = left
        code += "[-" + ">" * (length - left) + "[-]"
        code += "<" * (length - left) + "]"
    code += ">" * (length - pointer) + "+" * 48 + "."
    return code


def validate_syntax(code: str) -> None:
    invalid = set(code) - BF_COMMANDS
    if invalid:
        raise ValueError(f"Response contains non-Brainfuck characters: {sorted(invalid)!r}")

    depth = 0
    for command in code:
        if command == "[":
            depth += 1
        elif command == "]":
            depth -= 1
            if depth < 0:
                raise ValueError("Response has an unmatched closing bracket")
    if depth:
        raise ValueError("Response has an unmatched opening bracket")


def run_bf(interpreter: Path, code: str, input_data: str) -> str:
    """Run byte-cell Brainfuck; Latin-1 maps each test character to one byte."""
    validate_syntax(code)
    input_bytes = input_data.encode("latin-1")
    with tempfile.NamedTemporaryFile(mode="w", suffix=".bf", encoding="ascii") as source:
        source.write(code)
        source.flush()
        result = subprocess.run(
            [str(interpreter), "-b", source.name],
            input=input_bytes,
            capture_output=True,
            timeout=TIMEOUT_SECONDS,
            check=False,
        )

    if result.returncode != 0:
        error = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"Interpreter exited with status {result.returncode}: {error}"
        )
    return result.stdout.decode("latin-1")


def task(prompt: str, code: str, category: str, test_cases: list[tuple[str, str]],
         provenance: dict | None = None, family: str | None = None) -> dict:
    result = {
        "prompt": prompt,
        "code": code,
        "category": category,
        "family": family or category,
        "test_cases": [
            {"stdin": stdin, "expected_stdout": expected}
            for stdin, expected in test_cases
        ],
    }
    if provenance:
        if not isinstance(provenance, dict):
            raise ValueError("provenance must be a dict or None")
        if "url" not in provenance:
            raise ValueError("provenance dict must contain url")
        result["provenance"] = provenance
    return result


def build_tasks() -> list[dict]:
    tasks = []

    # Single ASCII constants exercise exact one-character output over the full
    # printable range, including whitespace and punctuation.
    for value in range(32, 127):
        tasks.append(task(
            f"Write a Brainfuck program that prints the character with ASCII code {value} and nothing else.",
            print_text(chr(value)),
            "constants",
            [("", chr(value))],
            family="ascii_constant",
        ))

    # Fixed strings include curated examples and deterministic word combinations.
    phrases = [
        "Hello, World!\n", "Hello!\n", "Hi\n", "Good morning.\n",
        "Brainfuck\n", "Fucker\n", "I love code.\n", "Keep it simple.\n",
        "The answer is 42.\n", "No extra output.\n", "abc123", "0123456789",
        "The quick brown fox.", "Pack my box with five dozen liquor jugs.",
        "OpenAI", "Hello, Brainfuck!", "A quick test.", "line one\nline two\n",
    ]
    words = [
        "apple", "bird", "blue", "bright", "code", "coffee", "day", "dream",
        "earth", "fast", "flower", "friend", "green", "happy", "home", "light",
        "little", "love", "moon", "music", "night", "ocean", "orange", "quiet",
        "river", "robot", "small", "star", "sun", "tree", "warm", "water",
    ]
    for index, word in enumerate(words):
        phrases.append(word.strip())
        phrases.append(word.strip() + "\n")
        other = words[(index * 7 + 3) % len(words)].strip()
        phrases.append(f"{word.strip()} {other}")
    for left in words:
        for right in words:
            phrases.append(f"{left.strip()} {right.strip()}")

    seen_phrases = set()
    for index, text in enumerate(phrases):
        if text in seen_phrases:
            continue
        seen_phrases.add(text)
        quoted = json.dumps(text, ensure_ascii=True)
        prompts = (
            f"Print exactly {quoted}, with no additional output.",
            f"Output only this exact text: {quoted}",
            f"Write a Brainfuck program that outputs {quoted} and nothing else.",
        )
        tasks.append(task(
            prompts[index % len(prompts)],
            print_text(text),
            "strings",
            [("", text)],
            family="fixed_string_output",
        ))

    # Sweep all printable characters across short and longer counter values.
    for value in range(32, 127):
        for count in range(1, 65):
            expected = chr(value) * count
            tasks.append(task(
                f"Print the character with ASCII code {value} exactly {count} times using a loop.",
                "+" * count + ">" + "+" * value + "<[>.<-]",
                "loops",
                [("", expected)],
                family="repeat_output_loop",
            ))
            tasks.append(task(
                f"Print the character with ASCII code {value} exactly {count} times without using any loops.",
                "+" * value + "." * count,
                "constants",
                [("", expected)],
                family="repeat_output_unrolled",
            ))

    # Fixed-length input operations have multiple independent test inputs.
    echo_inputs = (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!?",
        "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!?",
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!?",
    )
    for length in range(1, 65):
        cases = [(sample[:length], sample[:length]) for sample in echo_inputs]
        tasks.append(task(
            f"Read exactly {length} input characters and echo them in the same order. Input contains no NUL bytes.",
            ",." * length,
            "io-echo",
            cases,
            family="echo_fixed_length",
        ))

    line_inputs = (
        "", "A", "Hello, world!", "spaces and punctuation: !?",
        "brainfuck" * 8,
    )
    line_echo_code = "," + "-" * 10 + "[" + "+" * 10 + ".," + "-" * 10 + "]"
    tasks.append(task(
        "Read bytes through the first line-feed byte and echo the preceding bytes exactly; do not print the line feed.",
        line_echo_code,
        "io-echo",
        [(text + "\n", text) for text in line_inputs],
        family="echo_line",
    ))
    reverse_line_code = (
        ">," + "-" * 10 + "[" + "+" * 10 + ">," + "-" * 10 + "]<[.<]"
    )
    tasks.append(task(
        "Read one line of non-NUL ASCII terminated by line feed and print its characters in reverse order, without the line feed.",
        reverse_line_code,
        "string-transform",
        [(text + "\n", text[::-1]) for text in line_inputs],
        family="reverse_line",
    ))

    repeat_input_char = "," + "-" * 48 + ">,<[>.<-]"
    repeat_cases = [
        (str(count) + char, char * count)
        for count in range(10)
        for char in ("A", "x", "!", "0", " ")
    ]
    tasks.append(task(
        "Read an ASCII digit n followed by a non-NUL character c. Print c exactly n times, with no other output.",
        repeat_input_char,
        "loops",
        repeat_cases,
        family="repeat_input_ascii_count",
    ))
    raw_repeat_cases = [
        (chr(count) + chr(value), chr(value) * count)
        for count in (0, 1, 2, 5, 10, 127, 255)
        for value in (0, 32, 65, 126, 255)
    ]
    tasks.append(task(
        "Read a raw byte count n and a raw byte c. Print c exactly n times; n may be any value from 0 to 255.",
        ",>,<[>.<-]",
        "loops",
        raw_repeat_cases,
        family="repeat_input_raw_count",
    ))
    tasks.append(task(
        "Read a raw byte count n and print the ASCII character * exactly n times, including zero or 255 repetitions.",
        ",>" + "+" * 42 + "<[>.<-]",
        "loops",
        [(chr(count), "*" * count) for count in (0, 1, 2, 5, 10, 127, 255)],
        family="repeat_fixed_raw_value",
    ))

    count_up = "," + "-" * 48 + ">" + "+" * 49 + "<[>.+<-]"
    tasks.append(task(
        "Read one ASCII digit n and print the digits 1 through n in ascending order with no separators. Print nothing when n is 0.",
        count_up,
        "loops",
        [(str(number), "".join(str(value) for value in range(1, number + 1)))
         for number in range(10)],
        family="digit_count_up",
    ))

    count_down = (
        "," + "-" * 48
        + "[->+>+<<]>>[<<+>>-]<<>" + "+" * 48
        + "<[>.-<-]"
    )
    tasks.append(task(
        "Read one ASCII digit n and print the digits n down through 1 with no separators. Print nothing when n is 0.",
        count_down,
        "loops",
        [(str(number), "".join(str(value) for value in range(number, 0, -1)))
         for number in range(10)],
        family="digit_count_down",
    ))

    reverse_inputs = (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!?",
        "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!?",
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!?",
    )
    for length in range(2, 65):
        reverse_code = "," + ">," * (length - 1) + "." + "<." * (length - 1)
        tasks.append(task(
            f"Read exactly {length} input characters and print them in reverse order. None of the characters is NUL.",
            reverse_code,
            "string-transform",
            [(text[:length], text[:length][::-1]) for text in reverse_inputs],
            family="reverse_fixed_length",
        ))

    rotate_inputs = (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!?",
        "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!?",
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!?",
    )
    for length in range(2, 65):
        rotate_code = (
            "," + ">," * (length - 1)
            + "<" * (length - 2) + "." + ">." * (length - 2)
            + "<" * (length - 1) + "."
        )
        tasks.append(task(
            f"Read exactly {length} input characters and output them left-rotated by one position. None of the characters is NUL.",
            rotate_code,
            "string-transform",
            [(text[:length], text[1:length] + text[0]) for text in rotate_inputs],
            family="left_rotate_fixed_length",
        ))
    tasks.append(task(
        "Read one input character and print it twice with no separator. The input is not NUL.",
        ",..",
        "io-transform",
        [(char + "Z", char * 2) for char in ("A", "z", "0", "!", " ")],
    ))
    tasks.append(task(
        "Read one input character and print it three times with no separator. The input is not NUL.",
        ",...",
        "io-transform",
        [(char, char * 3) for char in ("A", "z", "0", "!", " ")],
    ))

    # Character shifts stay within printable ASCII, avoiding cell-wrap ambiguity.
    for shift in tuple(range(-16, 0)) + tuple(range(1, 17)):
        lower = 32 + max(0, -shift)
        upper = 126 - max(0, shift)
        operation = (
            f"add {shift} to its ASCII code" if shift > 0
            else f"subtract {-shift} from its ASCII code"
        )
        values = sorted({lower, (lower + upper) // 2, upper})
        tasks.append(task(
            f"Read one printable ASCII character with code {lower} through {upper}; {operation}, then print it.",
            "," + ("+" * shift if shift > 0 else "-" * -shift) + ".",
            "io-transform",
            [(chr(value), chr(value + shift)) for value in values],
            family="ascii_character_shift",
        ))
    tasks.append(task(
        "Read one uppercase ASCII letter and print its lowercase equivalent.",
        "," + "+" * 32 + ".",
        "io-transform",
        [(char, char.lower()) for char in ("A", "B", "M", "X", "Z")],
        family="ascii_case_conversion",
    ))
    tasks.append(task(
        "Read one lowercase ASCII letter and print its uppercase equivalent.",
        "," + "-" * 32 + ".",
        "io-transform",
        [(char, char.upper()) for char in ("a", "b", "m", "x", "z")],
        family="ascii_case_conversion",
    ))

    # Decimal arithmetic examples are tested across their complete stated domains.
    digit_setup = (
        ",>,>++++++[<<-------->>-]<<"
        ">>++++++[<-------->-]<"
    )
    digit_sum = digit_setup + "<[->+<]>" + "+" * 48 + "."
    sum_cases = [
        (str(left) + str(right), str(left + right))
        for left in range(10)
        for right in range(10 - left)
    ]
    tasks.append(task(
        "Read two ASCII decimal digits whose sum is at most 9. Add them and print the sum as one ASCII decimal digit.",
        digit_sum,
        "arithmetic",
        sum_cases,
    ))

    digit_subtract = digit_setup + "[-<->]<" + "+" * 48 + "."
    subtract_cases = [
        (str(left) + str(right), str(left - right))
        for left in range(10)
        for right in range(left + 1)
    ]
    tasks.append(task(
        "Read two ASCII decimal digits with the first digit greater than or equal to the second. Subtract the second from the first and print the result as one ASCII decimal digit.",
        digit_subtract,
        "arithmetic",
        subtract_cases,
    ))

    digit_multiply = (
        digit_setup
        + "<[->[->+>+<<]>>[<<+>>-]<<<]>>"
        + "+" * 48
        + "."
    )
    multiply_cases = [
        (str(left) + str(right), str(left * right))
        for left in range(10)
        for right in range(10)
        if left * right <= 9
    ]
    tasks.append(task(
        "Read two ASCII decimal digits whose product is at most 9. Multiply them and print the product as one ASCII decimal digit.",
        digit_multiply,
        "arithmetic",
        multiply_cases,
    ))

    small_byte_pairs = [(left, right) for left in range(16) for right in range(16)]
    edge_pairs = [(0, 0), (255, 0), (0, 255), (255, 255), (128, 128),
                  (255, 1), (1, 255), (100, 200), (200, 100)]
    addition_pairs = sorted(set(small_byte_pairs + edge_pairs))
    tasks.append(task(
        "Read two raw bytes, add them modulo 256, and print the one-byte result.",
        ",>,<[->+<]>.",
        "arithmetic",
        [(chr(left) + chr(right), chr((left + right) % 256))
         for left, right in addition_pairs],
    ))
    tasks.append(task(
        "Read two raw bytes and print their difference modulo 256 as one byte (first input minus second input).",
        ",>,[-<->]<.",
        "arithmetic",
        [(chr(left) + chr(right), chr((left - right) % 256))
         for left, right in addition_pairs],
    ))
    multiply_pairs = sorted(set(
        [(left, right) for left in range(16) for right in range(16)]
        + [(0, 255), (255, 0), (1, 255), (255, 1), (2, 127), (127, 2),
           (3, 85), (85, 3), (15, 17), (17, 15), (16, 15), (15, 16)]
    ))
    tasks.append(task(
        "Read two raw bytes whose product is at most 255. Multiply them and print the product as one raw byte.",
        ",>,<[->[->+>+<<]>>[<<+>>-]<<<]>>.",
        "arithmetic",
        [(chr(left) + chr(right), chr(left * right))
         for left, right in multiply_pairs],
    ))

    def raw_value_cases(length: int) -> list[tuple[str, list[int]]]:
        values = (
            [0] * length,
            [1] * length,
            [9] * min(length, 28) + [0] * max(0, length - 28),
            [index % 4 for index in range(length)],
        )
        if any(sum(row) > 255 for row in values):
            raise ValueError(f"Raw-byte sum test exceeds one byte for length {length}")
        return [("".join(map(chr, row)), row) for row in values]

    for length in range(2, 129):
        code = "," + ">,[<+>-]<" * (length - 1) + "."
        cases = [
            (stdin, chr(sum(values)))
            for stdin, values in raw_value_cases(length)
        ]
        tasks.append(task(
            f"Read exactly {length} raw input bytes, each with a value from 0 through 9. Print their sum modulo 256 as one raw byte.",
            code,
            "arithmetic",
            cases,
        ))

    for length in range(2, 65):
        code = ",." + ">,[<+>-]<." * (length - 1)
        cases = []
        for stdin, values in raw_value_cases(length):
            running = 0
            outputs = []
            for value in values:
                running += value
                outputs.append(chr(running))
            cases.append((stdin, "".join(outputs)))
        tasks.append(task(
            f"Read exactly {length} raw input bytes (values 0 through 9). After each byte, print the cumulative sum modulo 256 as one raw output byte.",
            code,
            "arithmetic",
            cases,
        ))

    def raw_product_program(length: int, *, emit_prefixes: bool) -> str:
        code = "," + ("." if emit_prefixes else "")
        multiply = ">,<[->[->+>+<<]>>[<<+>>-]<<<]>>[<<+>>-]<<"
        for _ in range(length - 1):
            code += multiply
            if emit_prefixes:
                code += "."
        if not emit_prefixes:
            code += "."
        return code

    def raw_product_cases(length: int) -> list[tuple[str, list[int]]]:
        return [
            ("".join(map(chr, values)), values)
            for values in (
                [0] * length,
                [1] * length,
                [2] * length,
                [9] * length,
                [index % 10 for index in range(1, length + 1)],
            )
        ]

    def product_mod(values: list[int]) -> int:
        result = 1
        for value in values:
            result = result * value % 256
        return result

    for length in range(2, 13):
        cases = [
            (stdin, chr(product_mod(values)))
            for stdin, values in raw_product_cases(length)
        ]
        tasks.append(task(
            f"Read {length} raw bytes, each from 0 through 9. Multiply them modulo 256 and print one raw result byte.",
            raw_product_program(length, emit_prefixes=False),
            "arithmetic",
            cases,
            family="raw_product_fold",
        ))

    for length in range(2, 9):
        cases = []
        for stdin, values in raw_product_cases(length):
            product = 1
            outputs = []
            for value in values:
                product = product * value % 256
                outputs.append(chr(product))
            cases.append((stdin, "".join(outputs)))
        tasks.append(task(
            f"Read {length} raw bytes, each from 0 through 9. After each byte, print the cumulative product modulo 256 as one raw byte.",
            raw_product_program(length, emit_prefixes=True),
            "arithmetic",
            cases,
            family="raw_product_fold",
        ))

    parity_code = ",>+<[->[->>+<<]>[<+>-]>[<+>-]<<<]"
    parity_cases = [(chr(value), "1" if value % 2 == 0 else "0") for value in range(256)]
    tasks.append(task(
        "Read one raw byte whose value is 0 through 255. Print ASCII 1 if it is even, otherwise ASCII 0.",
        parity_code + ">" + "+" * 48 + ".",
        "conditionals",
        parity_cases,
    ))
    tasks.append(task(
        "Read one raw byte whose value is 0 through 255. Print ASCII 1 if it is odd, otherwise ASCII 0.",
        parity_code + ">>" + "+" * 48 + ".",
        "conditionals",
        [(chr(value), "1" if value % 2 else "0") for value in range(256)],
    ))
    tasks.append(task(
        "Read one raw byte whose value is 0 through 255. Output the raw byte 1 for even values and 0 for odd values.",
        parity_code + ">.",
        "conditionals",
        [(chr(value), chr(1 if value % 2 == 0 else 0)) for value in range(256)],
    ))

    modulo_three_code = (
        ",>+<[->>>[>+<-]<[->+<]<[->+<]>>>[<<<+>>>-]<<<<]"
    )
    for remainder in range(3):
        tasks.append(task(
            f"Read one raw byte whose value is 0 through 255. Print ASCII 1 if its remainder when divided by 3 is {remainder}, otherwise print ASCII 0.",
            modulo_three_code + ">" * (remainder + 1) + "+" * 48 + ".",
            "conditionals",
            [(chr(value), "1" if value % 3 == remainder else "0") for value in range(256)],
        ))

    zero_flag = ",>+<[->[-]<]>" + "+" * 48 + "."
    nonzero_flag = ",>>+<<[->>[<+>-]<<]>" + "+" * 48 + "."
    tasks.append(task(
        "Read one raw byte and print ASCII 1 if it is zero, otherwise ASCII 0.",
        zero_flag,
        "conditionals",
        [(chr(value), "1" if value == 0 else "0") for value in range(256)],
    ))
    tasks.append(task(
        "Read one raw byte and print ASCII 1 if it is nonzero, otherwise ASCII 0.",
        nonzero_flag,
        "conditionals",
        [(chr(value), "1" if value != 0 else "0") for value in range(256)],
    ))
    for target in range(256):
        test_values = sorted({0, target, max(0, target - 1), min(255, target + 1), 255})
        equality_code = "," + "-" * target + ">+<[->[-]<]>" + "+" * 48 + "."
        tasks.append(task(
            f"Read one raw byte and print ASCII 1 if its value equals {target}, otherwise print ASCII 0.",
            equality_code,
            "conditionals",
            [(chr(value), "1" if value == target else "0") for value in test_values],
        ))

    tasks.append(task(
        "Read one non-NUL byte. Move its value from cell 0 to adjacent cell 1, leaving cell 0 zero. Print cell 0, then cell 1.",
        ",[->+<].>.",
        "cell-management",
        [(char, "\0" + char) for char in ("A", "z", "0", "!", " ", "\x7f")],
    ))
    tasks.append(task(
        "Read one byte and make a copy in adjacent cell 1 using cell 2 as scratch space, preserving the original in cell 0. Print cell 0 followed by cell 1.",
        ",[->+>+<<]>>[<<+>>-]<<.>.",
        "cell-management",
        [(char, char * 2) for char in ("A", "z", "0", "!", " ", "\x7f")],
    ))
    tasks.append(task(
        "Read one byte, clear the current cell to zero using a loop, then print the cell.",
        ",[-].",
        "cell-management",
        [(char, "\0") for char in ("A", "z", "0", "!", " ", "\x7f")],
    ))

    factorial_code = (
        "," + "-" * 48 + ">+<"
        + "[[->>>>+>+<<<<<]>>>>>[<<<<<+>>>>>-]<<<<<"
        + "[->[->+>+<<]>>[<<+>>-]<<<]"
        + ">[-]>[<+>-]<<"
        + ">>>>[<<<<+>>>>-]<<<<-]>."
    )
    tasks.append(task(
        "Read one ASCII digit from 0 through 5. Compute its factorial and output the result as one raw byte (not decimal text).",
        factorial_code,
        "algorithms",
        [(str(number), chr(value)) for number, value in enumerate((1, 1, 2, 6, 24, 120))],
        family="factorial",
    ))

    fibonacci_code = (
        "," + "-" * 48 + ">>+<<"
        + "[->.>[->+>+<<]>>[<<+>>-]<<<[->+<]>>[<<+>>-]<<<]"
    )
    fibonacci_cases = []
    for count in range(10):
        first, second = 0, 1
        values = []
        for _ in range(count):
            values.append(first)
            first, second = second, (first + second) % 256
        fibonacci_cases.append((str(count), "".join(chr(value) for value in values)))
    tasks.append(task(
        "Read one ASCII digit n from 0 through 9. Print the first n Fibonacci values as raw bytes, starting with 0, with no separators.",
        fibonacci_code,
        "algorithms",
        fibonacci_cases,
        family="fibonacci",
    ))

    for length in range(2, 65):
        base = "".join(chr((index * 17 + 1) % 256) for index in range(length))
        half = base[:length // 2]
        palindrome = half + (base[length // 2] if length % 2 else "") + half[::-1]
        test_inputs = (
            "A" * length,
            base,
            palindrome,
            "\0" + "\x07" * (length - 2) + "\0",
            "\0" + "\x07" * (length - 2) + "\xff",
        )
        tasks.append(task(
            f"Read exactly {length} raw bytes, including possible NUL bytes. Print ASCII 1 if the byte sequence is a palindrome, otherwise ASCII 0.",
            make_palindrome_program(length),
            "algorithms",
            [(text, "1" if text == text[::-1] else "0") for text in test_inputs],
            family="fixed_length_palindrome",
        ))

    fizzbuzz_output = "".join(
        ("FizzBuzz" if number % 15 == 0 else
         "Fizz" if number % 3 == 0 else
         "Buzz" if number % 5 == 0 else str(number)) + "\n"
        for number in range(1, 101)
    )
    fizzbuzz_code = (ROOT / "examples" / "fizzbuzz_1_100.bf").read_text(
        encoding="ascii"
    ).strip()
    tasks.append(task(
        "Implement classic FizzBuzz for integers 1 through 100 inclusive, one result per line. Print Fizz for multiples of 3, Buzz for multiples of 5, and FizzBuzz for multiples of both.",
        fizzbuzz_code,
        "algorithms",
        [("", fizzbuzz_output)],
        provenance={
            "url": "https://esolangs.org/wiki/FizzBuzz",
            "license": "CC0-1.0",
            "note": "Brainfuck example; output verified with Tritium.",
        },
        family="fizzbuzz_1_100",
    ))

    sys.path.insert(0, str(ROOT / "scripts"))
    from advanced_tasks import build_advanced_tasks
    tasks.extend(build_advanced_tasks())
    from algorithm_tasks import build_algorithm_tasks
    tasks.extend(build_algorithm_tasks())
    from verified_algorithms import build_verified_algorithm_tasks
    tasks.extend(build_verified_algorithm_tasks())
    from advanced_program_tasks import build_advanced_program_tasks
    tasks.extend(build_advanced_program_tasks())
    from v7_target_tasks import build_v7_target_tasks
    tasks.extend(build_v7_target_tasks())

    return tasks


def stratified_splits(tasks: list[dict]) -> dict[tuple[str, str], str]:
    """Assign a stable, approximately 80/10/10 split within each category."""
    by_category = {}
    for item in tasks:
        by_category.setdefault(item["category"], []).append(item)

    assignments = {}
    for category, items in by_category.items():
        ordered = sorted(
            items,
            key=lambda item: hashlib.sha256(
                f"{category}\0{item['prompt']}".encode("utf-8")
            ).digest(),
        )
        if len(ordered) < 3:
            split_counts = (len(ordered), 0, 0)
        else:
            validation_count = max(1, round(len(ordered) * 0.1))
            test_count = max(1, round(len(ordered) * 0.1))
            split_counts = (
                len(ordered) - validation_count - test_count,
                validation_count,
                test_count,
            )

        boundaries = (split_counts[0], split_counts[0] + split_counts[1])
        for index, item in enumerate(ordered):
            split = "train" if index < boundaries[0] else (
                "validation" if index < boundaries[1] else "test"
            )
            assignments[(category, item["prompt"])] = split
    return assignments


def verify_task(interpreter: Path, item: dict) -> dict:
    validate_syntax(item["code"])
    verified_cases = []
    for case in item["test_cases"]:
        actual = run_bf(interpreter, item["code"], case["stdin"])
        if actual != case["expected_stdout"]:
            raise RuntimeError(
                f"Verification failed for {item['prompt']!r} with stdin "
                f"{case['stdin']!r}: expected {case['expected_stdout']!r}, got {actual!r}"
            )
        verified_cases.append({
            "stdin": case["stdin"],
            "expected_stdout": case["expected_stdout"],
            "verified_stdout": actual,
        })

    record = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": item["prompt"]},
            {"role": "assistant", "content": item["code"]},
        ],
        "category": item["category"],
        "family": item["family"],
        "test_cases": verified_cases,
    }
    if "provenance" in item:
        record["provenance"] = item["provenance"]
    return record


def write_file(path: Path, content: str, *, force: bool) -> None:
    if force:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as temporary:
            temporary.write(content)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_path = Path(temporary.name)
        try:
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)
        return

    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
            output.write(content)
    except Exception:
        path.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--interpreter", type=Path,
        default=Path(os.environ.get("BRAINFUCK_INTERPRETER", DEFAULT_INTERPRETER)),
        help="Brainfuck interpreter executable (default: %(default)s)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "dataset",
        help="directory for train/validation/test/challenge JSONL files (default: %(default)s)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="replace generated files if they already exist",
    )
    args = parser.parse_args()

    interpreter = args.interpreter.expanduser().resolve()
    if not interpreter.is_file() or not os.access(interpreter, os.X_OK):
        parser.error(
            f"Brainfuck interpreter is missing or not executable: {interpreter}. "
            "Pass --interpreter or set BRAINFUCK_INTERPRETER."
        )

    output_dir = args.output_dir.expanduser()
    output_names = [f"{split}.jsonl" for split in OUTPUT_SPLITS] + ["manifest.json"]
    existing = [output_dir / name for name in output_names if (output_dir / name).exists()]
    if existing and not args.force:
        parser.error(
            "Generated output already exists: "
            + ", ".join(str(path) for path in existing)
            + ". Use --force to replace it."
        )

    grouped = {name: [] for name in OUTPUT_SPLITS}
    category_split_counts = Counter()
    family_split_counts = Counter()
    verified_cases = 0
    tasks = build_tasks()
    prompts = [item["prompt"] for item in tasks]
    if len(prompts) != len(set(prompts)):
        raise ValueError("Dataset contains duplicate prompts; refusing ambiguous records")

    challenge_families_present = {
        item["family"] for item in tasks if item["family"] in CHALLENGE_FAMILIES
    }
    if challenge_families_present != CHALLENGE_FAMILIES:
        missing = sorted(CHALLENGE_FAMILIES - challenge_families_present)
        raise ValueError(f"Required held-out challenge families are missing: {missing}")
    train_only_families_present = {
        item["family"] for item in tasks if item["family"] in TRAIN_ONLY_FAMILIES
    }
    if train_only_families_present != TRAIN_ONLY_FAMILIES:
        missing = sorted(TRAIN_ONLY_FAMILIES - train_only_families_present)
        raise ValueError(f"Required training families are missing: {missing}")

    regular_tasks = [
        item for item in tasks
        if item["family"] not in (CHALLENGE_FAMILIES | TRAIN_ONLY_FAMILIES)
    ]
    split_assignments = stratified_splits(regular_tasks)
    for item in tasks:
        record = verify_task(interpreter, item)
        if item["family"] in CHALLENGE_FAMILIES:
            split = CHALLENGE_SPLIT
        elif item["family"] in TRAIN_ONLY_FAMILIES:
            split = "train"
        else:
            split = split_assignments[(item["category"], item["prompt"])]
        grouped[split].append(record)
        category_split_counts[(item["category"], split)] += 1
        family_split_counts[(item["family"], split)] += 1
        verified_cases += len(record["test_cases"])

    output_dir.mkdir(parents=True, exist_ok=True)
    payloads = {
        f"{split}.jsonl": "".join(
            json.dumps(record, ensure_ascii=True) + "\n" for record in grouped[split]
        )
        for split in OUTPUT_SPLITS
    }
    manifest = {
        "schema_version": 1,
        "interpreter": str(interpreter),
        "test_case_io_encoding": "Latin-1: each character maps to one input/output byte",
        "external_sources": sorted({
            item["provenance"]["url"]
            for item in tasks
            if isinstance(item.get("provenance"), dict)
            and "url" in item["provenance"]
        }),
        "records_total": len(tasks),
        "verified_test_cases": verified_cases,
        "records_by_split": {split: len(grouped[split]) for split in OUTPUT_SPLITS},
        "records_by_category": {
            category: sum(category_split_counts[(category, split)] for split in OUTPUT_SPLITS)
            for category in sorted({item["category"] for item in tasks})
        },
        "records_by_category_and_split": {
            category: {
                split: category_split_counts[(category, split)] for split in OUTPUT_SPLITS
            }
            for category in sorted({item["category"] for item in tasks})
        },
        "records_by_family": {
            family: sum(family_split_counts[(family, split)] for split in OUTPUT_SPLITS)
            for family in sorted({item["family"] for item in tasks})
        },
        "records_by_family_and_split": {
            family: {
                split: family_split_counts[(family, split)] for split in OUTPUT_SPLITS
            }
            for family in sorted({item["family"] for item in tasks})
        },
        "challenge_families": sorted(CHALLENGE_FAMILIES),
        "challenge_usage": "evaluation only; families excluded from train/validation/test",
        "train_only_families": sorted(TRAIN_ONLY_FAMILIES),
        "split_rule": "stable SHA-256 ordering stratified by category; approximately 80/10/10 for regular splits",
    }
    payloads["manifest.json"] = json.dumps(manifest, indent=2, sort_keys=True) + "\n"

    for filename, content in payloads.items():
        write_file(output_dir / filename, content, force=args.force)

    print(f"Wrote {len(tasks)} verified records to {output_dir}")
    print(f"Verified test cases: {verified_cases}")
    print("Splits: " + ", ".join(
        f"{split}={len(grouped[split])}" for split in OUTPUT_SPLITS
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
