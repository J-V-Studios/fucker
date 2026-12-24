#!/usr/bin/env python3
"""Verified advanced Brainfuck algorithm families."""


def task(prompt, code, category, test_cases, family):
    from make_dataset import task as make_task
    return make_task(prompt, code, category, test_cases, family=family)


def build_algorithm_tasks():
    tasks = []

    modulo_code = ",>+<[->>>[>+<-]<[->+<]<[->+<]>>>[<<<+>>>-]<<<<]"
    for remainder in range(3):
        test_cases = []
        for value in range(256):
            test_cases.append((chr(value), "1" if value % 3 == remainder else "0"))
        tasks.append(task(
            f"Read one raw byte. Print ASCII 1 if it is congruent to {remainder} modulo 3, otherwise ASCII 0.",
            modulo_code + ">" * (remainder + 1) + "+" * 48 + ".",
            "algorithms", test_cases,
            f"raw_mod_3_remainder_{remainder}",
        ))

    # Proven byte copy and conditional patterns are also useful composition units.
    tasks.append(task(
        "Read one byte and copy it into the adjacent cell, preserving the source. Print the source then the copy.",
        ",[->+>+<<]>>[<<+>>-]<<.>.", "algorithms",
        [(char, char * 2) for char in ("A", "z", "0", "!", " ", "\x7f")],
        "copy_preserve_source_verified",
    ))

    return tasks
