#!/usr/bin/env python3
"""High-value Brainfuck target families for candidate v7."""


def task(prompt, code, category, test_cases, family):
    from make_dataset import task as make_task
    return make_task(prompt, code, category, test_cases, family=family)


def bf_echo() -> str:
    return ",."


def bf_reverse_two() -> str:
    return ",>,.<."


def bf_reverse_three() -> str:
    return ",>,>,.<.<."


def bf_reverse_four() -> str:
    return ",>,>,>,.<.<.<."


def bf_set_ascii(value: int) -> str:
    for counter in range(9, 1, -1):
        quotient, remainder = divmod(value, counter)
        if quotient >= 2:
            return "+" * counter + "[>" + "+" * quotient + "<-]>" + "+" * remainder + "."
    return "+" * value + "."


def bf_print_pair(a: int, b: int) -> str:
    return bf_set_ascii(a)[:-1] + bf_set_ascii(b)


def build_v7_target_tasks():
    tasks = []

    # Echo is a core primitive. Every printable and control boundary is tested.
    echo_chars = tuple(range(32, 127)) + (0, 9, 10)
    for char_code in echo_chars:
        char = chr(char_code)
        prompt = f"Read exactly one byte with no extra input and print it unchanged. Test byte is ASCII {char_code}."
        tasks.append(task(prompt, bf_echo(), "io-echo", [(char, char)], "echo_single_byte"))

    # ASCII constants are one-character programs; prompt variants are deliberate.
    for char_code in range(32, 127):
        prompt_forms = (
            f"Write Brainfuck that prints ASCII {char_code} and nothing else.",
            f"Print exactly one character with code {char_code}; no newline or extra output.",
            f"Output the character whose ASCII code is {char_code} and stop.",
        )
        char = chr(char_code)
        for index, prompt in enumerate(prompt_forms):
            tasks.append(task(prompt, bf_set_ascii(char_code), "constants",
                              [("", char)], f"ascii_{char_code}_variant_{index}"))

    # Fixed reverse families cover length 2 through 8.
    reverse_functions = (bf_reverse_two, bf_reverse_three, bf_reverse_four)
    for length in range(2, 7):
        if length == 2:
            code = bf_reverse_two()
        elif length == 3:
            code = bf_reverse_three()
        elif length == 4:
            code = bf_reverse_four()
        else:
            code = "," + ">," * (length - 1) + "." + "<." * (length - 1)
        for text in ("A" * length, "12345678"[:length], "xyzXYZ"[:length],
                     "!@#$%^&"[:length]):
            tasks.append(task(
                f"Read exactly {length} bytes and print them in reverse order with no separator or newline. Example input {repr(text)}.",
                code, "string-transform", [(text, text[::-1])],
                f"reverse_exact_{length}",
            ))

    # Echo/copy patterns are distinct prompts for the same low-level primitive.
    for char in ("A", "Q", "z", "0", "!", " ", "\n"):
        tasks.append(task(
            f"Read exactly one byte and copy it to output; input case {repr(char)}.",
            ",.", "io-echo", [(char, char)], "echo_copy_distinct",
        ))

    return tasks
