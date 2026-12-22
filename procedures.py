"""A bounded two-ended output tape. Only the training teacher sees a syntax rule."""

from collections import deque

import numpy as np

from syntax import train_rules
from world import (
    BIND,
    BLANK,
    CODE,
    DOC,
    END,
    FIND,
    FWD,
    INNER,
    INPUT,
    MARK,
    NEST,
    OP,
    REV,
    VOCAB,
    WORDS,
    A,
    B,
    K,
)

LEFT, RIGHT, EMPTY = FIND, BIND, BLANK
NAMES = {LEFT: "left", RIGHT: "right", EMPTY: "empty"}
MAX_OUTPUT = 16  # seed, up to seven action/operand pairs, stop
WINDOW = 26


def describe(tokens):
    return " ".join(NAMES.get(t, WORDS[t]) for t in tokens)


def demonstrations(rng, size):
    forms, order = train_rules(rng, size, rng.integers(FWD, REV + 1, size))
    nested = order[0] == NEST
    width = forms.shape[1]
    rows = np.arange(size)[:, None]
    split = (
        (forms == INNER).argmax(axis=1) if nested else np.where(order == REV, width, 0)
    )
    indices = np.arange(width - int(nested))[None, :]
    left = indices < split[:, None]
    source = np.where(left, split[:, None] - 1 - indices, indices + int(nested))
    actions = np.stack([np.where(left, LEFT, RIGHT), forms[rows, source]], axis=2)
    seq = np.zeros((size, WINDOW + 1), dtype=np.int64)
    seq[:, 0] = DOC
    seq[:, 1] = order
    seq[:, 2 : 2 + width] = forms
    seq[:, 2 + width] = CODE
    start = 3 + width
    seq[:, start] = INPUT if nested else EMPTY
    stop = start + 1 + 2 * indices.size
    seq[:, start + 1 : stop] = actions.reshape(size, -1)
    seq[:, stop] = END
    targets = np.full_like(seq, -100)
    targets[:, start : stop + 1] = seq[:, start : stop + 1]
    return np.stack([seq[:, :-1], targets[:, 1:]])


def emit(program, fields):
    """Run a predicted procedure over (head, tail, number) records, without a manual."""
    if not 4 <= len(program) <= MAX_OUTPUT or len(program) % 2 or program[-1] != END:
        raise ValueError("invalid procedure length or terminator")
    if program[0] not in (INPUT, EMPTY):
        raise ValueError("invalid initial tape")
    tape = deque([INPUT] if program[0] == INPUT else [])
    actions = []
    for side, value in zip(program[1:-1:2], program[2:-1:2], strict=True):
        if side not in (LEFT, RIGHT):
            raise ValueError("unknown insertion")
        if value not in (A, B, K) and not MARK <= value < VOCAB:
            raise ValueError("unknown field")
        actions.append((tape.appendleft if side == LEFT else tape.append, value))
    for head, tail, number in fields:
        record = {A: head, B: tail, K: number}
        for push, value in actions:
            push(record.get(value, value))
    return [CODE, *tape, END]


def translate(program, goal, lex):
    fields = [(*lex[verb - OP], arg) for verb, arg in goal]
    try:
        return emit(program, fields)
    except ValueError:
        return []
