"""Run a user-supplied dialect using a frozen ManualLab model."""

import argparse
from pathlib import Path

import numpy as np
import torch

from evaluate import decode, load, lookup
from machine import execute, parse
from world import (
    END,
    FIRST,
    FWD,
    INNER,
    LENGTH,
    MARK,
    NEST,
    NUM,
    OP,
    OPS,
    REV,
    SECOND,
    TASK,
    WORDS,
    A,
    B,
    K,
    render,
)


def read_manual(path):
    rows = [
        line.split()
        for line in path.read_text(encoding="utf8").splitlines()
        if line.strip()
    ]
    direction = WORDS.index(rows[0][0])
    form = [WORDS.index(word) for word in rows[0][1:]]
    if (
        direction not in (FWD, REV, NEST)
        or not 4 <= len(form) <= 7
        or sorted(x for x in form if x < MARK)
        != ([A, B, K, INNER] if direction == NEST else [A, B, K])
    ):
        raise ValueError(
            "Expected 4 to 7 slots with $head $tail $n and, for nest, $inner"
        )
    mapping = {}
    for name, head, tail in rows[1:]:
        pair = (WORDS.index(head), WORDS.index(tail))
        if not (FIRST <= pair[0] < SECOND <= pair[1] < MARK) or name in mapping:
            raise ValueError(f"Bad entry for {name}")
        mapping[name] = pair
    if set(mapping) != set(OPS) or len(set(mapping.values())) != len(OPS):
        raise ValueError("Provide one distinct spelling for each operation")
    return np.array([mapping[name] for name in OPS]), np.array(form), direction


@torch.inference_mode()
def play(checkpoint, manual, goal, values):
    lex, form, order = read_manual(manual)
    ids = [WORDS.index(word) for word in goal.split()]
    if len(ids) not in (4, 6, 8) or any(not OP <= v < OP + len(OPS) for v in ids[::2]):
        raise ValueError("Expected two to four verb and integer pairs")
    if any(not NUM <= k < NUM + 8 for k in ids[1::2]):
        raise ValueError("Arguments must be 1 to 8")
    model, _ = load(checkpoint)
    n = len(ids) // 2
    prompt = np.array([[TASK] + ids])
    query = decode(model, prompt, n + 2)
    refs, _ = lookup(
        query, lex[None], form[None], [order], np.random.default_rng(34), False
    )
    context = np.column_stack((prompt, query, refs))
    raw = decode(model, context, min(10 * n + 3, LENGTH + 1 - context.shape[1]))[0]
    print(render(prompt[0]))
    print(render(query[0]))
    print(render(refs[0]))
    print(render(raw[: 3 * n + 1]))
    code = raw[3 * n + 1 :].tolist()
    if END in code:
        code = code[: code.index(END) + 1]
    print(render(code))
    try:
        program = parse(code, lex.tolist(), form.tolist(), order)
    except ValueError as exc:
        raise SystemExit(f"Program rejected by the interpreter: {exc}") from exc
    print("Input", values)
    print("Produced", execute(program, values))
    expected = np.array(ids).reshape(-1, 2).tolist()
    print("Expected", execute(expected, values))
    if program != expected:
        raise SystemExit("Program does not match requested steps")
    print("All instructions match.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("manual", type=Path)
    parser.add_argument("goal")
    parser.add_argument("--values", nargs="+", type=int, default=[4, 2, 7, 1])
    play(**vars(parser.parse_args()))
