#!/usr/bin/env python3
"""Advanced Brainfuck records that have passed Tritium verification."""


def task(prompt: str, code: str, category: str,
         test_cases: list[tuple[str, str]], family: str) -> dict:
    from make_dataset import task as make_task
    return make_task(prompt, code, category, test_cases, family=family)


def build_advanced_tasks() -> list[dict]:
    """Build only proven primitive/array tasks.

    The initial implementation deliberately stays small. Complex machine-cell
    algorithms are added only after their exact BF implementations pass every
    test case under Tritium.
    """
    tasks = []

    # Exhaustive raw-byte add, subtract, and copy primitives.
    pairs = sorted(set(
        [(left, right) for left in range(17) for right in range(17)]
        + [(0, 255), (255, 0), (255, 255), (128, 127), (127, 128),
           (200, 100), (100, 200), (1, 254), (254, 1)]
    ))

    for left, right in pairs:
        stdin = chr(left) + chr(right)
        tasks.append(task(
            f"Read raw byte {left}, then raw byte {right}. Add their values modulo 256 and print one raw byte.",
            ",>,<[->+<]>.", "arithmetic",
            [(stdin, chr((left + right) % 256))], "raw_byte_add",
        ))
        tasks.append(task(
            f"Read raw byte {left}, then raw byte {right}. Subtract the second from the first modulo 256 and print one raw byte.",
            ",>,[-<->]<.", "arithmetic",
            [(stdin, chr((left - right) % 256))], "raw_byte_subtract",
        ))

    # General-input examples, checked on boundaries and multiple unseen inputs.
    equality = ",>,[-<->]<>+<[->[-]<]>" + "+" * 48 + "."
    equality_pairs = sorted({
        (left, right)
        for left in range(256)
        for right in (left, (left + 1) % 256, (left - 1) % 256, 0, 255)
    })
    tasks.append(task(
        "Read two raw bytes. Print ASCII 1 if their values are equal, otherwise print ASCII 0.",
        equality, "conditionals",
        [(chr(left) + chr(right), "1" if left == right else "0")
         for left, right in equality_pairs],
        "raw_byte_equality_general",
    ))

    parse_two_digits = "," + "-" * 48 + "[>++++++++++<-]>>," + "-" * 48 + "[<+>-]<."
    tasks.append(task(
        "Read exactly two ASCII decimal digits representing a number 00 through 99. Print the numeric value as one raw byte, not as decimal text.",
        parse_two_digits, "arithmetic",
        [(f"{value:02}", chr(value)) for value in range(100)],
        "parse_two_ascii_digits",
    ))

    line_length = ",----------[++++++++++>+<,----------]>."
    lines = ["", "a", "hello", "space and tabs\t", "x" * 127, "x" * 255]
    tasks.append(task(
        "Read bytes until a line-feed terminator. The line contains 0 through 255 bytes and no line feeds. Print its length as one raw byte; do not print the terminator.",
        line_length, "string-transform",
        [(line + "\n", chr(len(line))) for line in lines],
        "line_length_raw_byte",
    ))

    digit_setup = ",>,>++++++[<<-------->>-]<<>>++++++[<-------->-]<"
    digit_pairs = [(a, b) for a in range(10) for b in range(10)]
    operations = (
        ("sum", "<[->+<]>.", lambda a, b: a + b),
        ("product", "<[->[->+>+<<]>>[<<+>>-]<<<]>>.", lambda a, b: a * b),
        ("first minus second modulo 256", "[-<->]<.", lambda a, b: (a - b) % 256),
    )
    for description, suffix, calculate in operations:
        tasks.append(task(
            f"Read two ASCII decimal digits. Compute their {description} and print the numeric result as one raw byte, not ASCII digits.",
            digit_setup + suffix, "arithmetic",
            [(f"{a}{b}", chr(calculate(a, b))) for a, b in digit_pairs],
            "ascii_digit_pair_" + ("difference" if description.startswith("first") else description),
        ))

    # Fixed-width array maximum/minimum/sum operations, one length at a time.
    def array_values(length: int) -> list[list[int]]:
        return [
            [0] * length,
            [1] * length,
            [index % 11 for index in range(length)],
            [(length - index) % 11 for index in range(length)],
            [10] * length,
        ]

    for length in range(2, 17):
        # Echo and reverse are emitted in separate, proven existing families.
        sum_code = "," + ">,[<+>-]<" * (length - 1) + "."
        sum_cases = []
        for values in array_values(length):
            stdin = "".join(chr(value) for value in values)
            total = sum(values)
            if total <= 255:
                sum_cases.append((stdin, chr(total)))
        if sum_cases:
            tasks.append(task(
                f"Read exactly {length} raw bytes, each from 0 through 10. Print their sum as one raw byte.",
                sum_code, "arithmetic", sum_cases, "raw_array_sum",
            ))

        prefix_code = ",." + ">,[<+>-]<." * (length - 1)
        prefix_cases = []
        for values in array_values(length):
            stdin = "".join(chr(value) for value in values)
            running = 0
            outputs = []
            for value in values:
                running += value
                if running <= 255:
                    outputs.append(chr(running))
            if len(outputs) == length:
                prefix_cases.append((stdin, "".join(outputs)))
        if prefix_cases:
            tasks.append(task(
                f"Read exactly {length} raw bytes and print each prefix sum as a raw output byte.",
                prefix_code, "arithmetic", prefix_cases, "raw_array_prefix_sum",
            ))

    # General-purpose cell copy/zero/move patterns.
    management_cases = (
        ("A", "A"), ("z", "z"), ("0", "0"), ("!", "!"), (" ", " "), ("\x7f", "\x7f")
    )
    tasks.append(task(
        "Read one byte and copy it into the adjacent cell without destroying the original. Print the original and copy.",
        ",[->+>+<<]>>[<<+>>-]<<.>.", "cell-management",
        [(char, char * 2) for char, _ in management_cases], "copy_preserve_source",
    ))
    tasks.append(task(
        "Read one byte, move it to the adjacent cell, clear the source, and print source followed by destination.",
        ",[->+<].>.", "cell-management",
        [(char, "\0" + char) for char, _ in management_cases], "move_and_clear",
    ))

    return tasks
