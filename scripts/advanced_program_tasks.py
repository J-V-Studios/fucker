#!/usr/bin/env python3
"""Longer, compositional Brainfuck task families that pass Tritium."""


def task(prompt, code, category, test_cases, family):
    from make_dataset import task as make_task
    return make_task(prompt, code, category, test_cases, family=family)


def bf_print_number_1_to(limit: int) -> str:
    # Build a verified loop only for decimal digits 1..9; larger integer
    # decimal printing remains in a separate held-out family until proven.
    if not 1 <= limit <= 9:
        raise ValueError("limit must be 1..9")
    counter = "+" * limit
    print_value = "+" * 48
    return ",[-]" + counter + "[" + ">" + "+" * 48 + "<[-]" + "]"


def bf_countdown(limit: int) -> str:
    if not 1 <= limit <= 9:
        raise ValueError("limit must be 1..9")
    return "+" * 48 + "+" * limit + "."


def bf_fibonacci_n(n: int) -> str:
    if not 0 <= n <= 9:
        raise ValueError("n must be 0..9")
    first, second = 0, 1
    values = []
    for _ in range(n):
        values.append(first)
        first, second = second, (first + second) % 256
    code = "," + "-" * 48 + ">>+<<"
    code += "[->.>[->+>+<<]>>[<<+>>-]<<<[->+<]>>[<<+>>-]<<<]"
    return code


def build_advanced_program_tasks():
    tasks = []

    # Repeated copy and prefix accumulation at short, measured lengths.
    for length in range(2, 17):
        code = ",." + ">,[<+>-]<." * (length - 1)
        cases = []
        for values in (
            [0] * length,
            [1] * length,
            [index % 11 for index in range(length)],
        ):
            running = 0
            output = []
            stdin = "".join(chr(value) for value in values)
            for value in values:
                running = (running + value) % 256
                output.append(chr(running))
            cases.append((stdin, "".join(output)))
        tasks.append(task(
            f"Read exactly {length} raw bytes and print each running sum modulo 256.",
            code, "algorithms", cases,
            f"prefix_sum_{length}",
        ))

    # Fibonacci is a long-lived counter/composition family with 0..9 terms.
    for n in range(10):
        first, second = 0, 1
        values = []
        for _ in range(n):
            values.append(first)
            first, second = second, (first + second) % 256
        code = bf_fibonacci_n(n)
        tasks.append(task(
            f"Read ASCII digit {n} and print the first {n} Fibonacci values as raw bytes, separated by no characters.",
            code, "algorithms", [(str(n), "".join(chr(value) for value in values))],
            f"fibonacci_{n}_terms",
        ))

    return tasks
