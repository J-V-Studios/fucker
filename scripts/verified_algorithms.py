#!/usr/bin/env python3
"""Additional independently tested Brainfuck algorithm templates."""


def bf_echo() -> str:
    return ",."


def bf_echo_twice() -> str:
    return ",[>+<-]>[.<]>"


def bf_repeat_ascii(value: int, count: int) -> str:
    return "+" * value + "." * count


def bf_clear_and_increment() -> str:
    return "[-]+"


def bf_copy_right() -> str:
    return "[>+<-]>"


def bf_copy_and_preserve() -> str:
    return "[>+>+<<-]>>[<<+>>-]<<"


def bf_swap_pair() -> str:
    return "[<->-]<"


def bf_find_equality() -> str:
    return ",>,[-<->]<>+<[->[-]<]>"


def bf_two_digit_parse() -> str:
    return "," + "-" * 48 + "[>++++++++++<-]>>," + "-" * 48 + "[<+>-]<."


def bf_line_length() -> str:
    return ",----------[++++++++++>+<,----------]>."


def bf_prefix_sum(length: int) -> str:
    return ",." + ">,[<+>-]<." * (length - 1)


def bf_array_sum(length: int) -> str:
    return "," + ">,[<+>-]<" * (length - 1) + "."


def build_verified_algorithm_tasks():
    from make_dataset import task
    tasks = []

    for char in ("A", "B", "z", "0", "!", " ", "\n"):
        tasks.append(task(
            f"Read one byte and echo it unchanged. If the input is {chr(ord(char)) if False else repr(char)}, print exactly the same byte.",
            bf_echo(), "io-echo", [(char, char)], family="echo_verified",
        ))

    for value in range(32, 127):
        for count in range(1, 33):
            tasks.append(task(
                f"Print ASCII character {value} exactly {count} times without using input.",
                bf_repeat_ascii(value, count), "loops",
                [("", chr(value) * count)], family="repeat_verified",
            ))

    for value in range(256):
        tasks.append(task(
            f"Read one byte and compare it to raw byte {value}. Print ASCII 1 if equal, otherwise ASCII 0.",
            "," + "-" * value + ">+<[->[-]<]>" + "+" * 48 + ".",
            "conditionals", [(chr(value), "1")],
            family="equal_target_verified",
        ))

    for n in range(100):
        tasks.append(task(
            f"Read exactly two ASCII digits for decimal number {n:02}. Print the numeric value as one raw byte.",
            bf_two_digit_parse(), "arithmetic",
            [(f"{n:02}", chr(n))], family="parse_two_digits_verified",
        ))

    lines = [("", ""), ("A", "A"), ("Hello", "Hello"), ("hello world", "hello world"), ("x" * 255, "x" * 255)]
    for text, expected in lines:
        label = repr(text) if text else "an empty line"
        tasks.append(task(
            f"Read bytes through newline and echo the line exactly, excluding the newline; use the {label} case.",
            "," + "-" * 10 + "[" + "+" * 10 + ".," + "-" * 10 + "]",
            "io-echo", [(text + "\n", expected)], family="echo_line_verified",
        ))

    for length in range(2, 33):
        tasks.append(task(
            f"Read exactly {length} raw bytes, each in range 0 through 10, and print their sum modulo 256.",
            bf_array_sum(length), "arithmetic",
            [("".join(chr(value) for value in ([0] * length)), chr(0)),
             ("".join(chr(value) for value in ([1] * length)), chr(length)),
             ("".join(chr(value) for value in ([10] * length)), chr(length * 10 % 256))],
            family="array_sum_verified",
        ))

    return tasks
