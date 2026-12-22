"""Admission and disk storage for frozen syntax procedures."""

import json
from pathlib import Path

from machine import parse
from procedures import translate
from world import (
    FIRST,
    FWD,
    INNER,
    MARK,
    NEST,
    NUM,
    OP,
    REV,
    SECOND,
    WORDS,
    A,
    B,
    K,
    render,
)


def accepts(rule, program):
    if not 5 <= len(rule) <= 8:
        return False
    order, *form = rule
    roles = [A, B, K, INNER] if order == NEST else [A, B, K]
    if order not in (FWD, REV, NEST) or sorted(v for v in form if v < MARK) != roles:
        return False
    glossary = [[FIRST + i, SECOND + 2 - i] for i in range(3)]
    for goal in (
        [[OP, NUM]],
        [[OP + 2, NUM + 3], [OP, NUM + 6], [OP + 1, NUM + 1]],
    ):
        code = translate(program, goal, glossary)
        try:
            if parse(code, glossary, form, order) != goal:
                return False
        except ValueError:
            return False
    return True


def save(path: Path, candidates):
    entries = {
        render(rule): program
        for rule, program in candidates.items()
        if accepts(rule, program)
    }
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(entries, f, sort_keys=True, separators=(",", ":"))
        f.write("\n")


def reload_bank(path: Path):
    entries = json.loads(path.read_text(encoding="utf8"))
    bank = {}
    for name, program in entries.items():
        rule = tuple(WORDS.index(t) for t in name.split())
        if (
            not isinstance(program, list)
            or not all(type(x) is int for x in program)
            or not accepts(rule, program)
        ):
            raise ValueError(f"Rejected saved procedure for {name}")
        bank[rule] = program
    return bank
