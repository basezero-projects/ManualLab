"""Post hoc 003B check. Vary slot order and insert a single punctuation token."""

import argparse
import json
from itertools import permutations
from pathlib import Path

from evaluate import load
from evaluate_skills import compile_batch
from machine import parse
from procedures import describe, translate
from syntax import held_nested
from world import INNER, MARK, NEST, NUM, OP, VOCAB, A, B, K, render


def inspect_rules(checkpoint, dest):
    model, saved = load(checkpoint)
    if saved["meta"]["experiment"] != "003b":
        raise ValueError("Expected the frozen 003B compiler")
    lex = [[48, 80], [49, 81], [50, 82]]
    goal = [[OP, NUM + 2], [OP + 1, NUM + 1], [OP + 2, NUM + 4]]
    rows: list[dict] = []
    for width in (4, 5):
        rules = []
        for order in permutations((A, B, K, INNER)):
            if width == 4:
                rules.append((NEST, *order))
            else:
                for pos in range(5):
                    for literal in range(MARK, VOCAB):
                        rules.append((NEST, *order[:pos], literal, *order[pos:]))
        programs = compile_batch(model, rules)
        for rule, p in zip(rules, programs, strict=True):
            code = translate(p, goal, lex)
            try:
                exact = parse(code, lex, list(rule[1:]), NEST) == goal
            except ValueError:
                exact = False
            rows.append(
                {
                    "rule": render(rule),
                    "reserved_order": held_nested(rule),
                    "procedure": describe(p),
                    "code": render(code),
                    "exact": exact,
                }
            )
    with dest.open("x", encoding="utf8", newline="\n") as f:
        for row in rows:
            print(json.dumps(row), file=f)
    for w in (4, 5):
        for held in (False, True):
            group = [
                r
                for r in rows
                if len(r["rule"].split()) == w + 1 and r["reserved_order"] == held
            ]
            print(w, held, sum(r["exact"] for r in group), len(group))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("dest", type=Path)
    inspect_rules(**vars(cli.parse_args()))
