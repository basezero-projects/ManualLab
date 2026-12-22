"""Experiment 002. Structural splits are independent of the punctuation alphabet."""

from functools import lru_cache
from itertools import permutations

import numpy as np

from world import INNER, INPUT, MARK, NEST, NEW, A, B, K

FLAT_WIDTHS = (4, 6, 7)
NEST_WIDTHS = (5, 6, 7)


def shape(line):
    return tuple(int(x) if x < MARK else MARK for x in line)


def reserved_flat():
    layouts = set()
    for row in NEW:
        line = [*row, MARK]
        layouts.add(shape(line))
        i = line.index(K)
        line[i], line[-1] = line[-1], line[i]
        layouts.add(shape(line))
    return layouts


HELD_SIX = reserved_flat()


def held_nested(line):
    return line.index(K) < line.index(INNER) < min(line.index(A), line.index(B))


@lru_cache(None)
def layouts(width, nested, held=False):
    roles = (A, B, K, INNER) if nested else (A, B, K)
    rows = []
    for positions in permutations(range(width), len(roles)):
        rule = [MARK] * width
        for slot, token in zip(positions, roles, strict=True):
            rule[slot] = token
        excluded = held_nested(rule) if nested else tuple(rule) in HELD_SIX
        if excluded == held:
            rows.append(rule)
    return np.asarray(rows, dtype=np.int64)


def instantiate(rng, rows):
    marks = rng.random((len(rows), 16)).argsort(axis=1)[:, : rows.shape[1]] + MARK
    return np.where(rows == MARK, marks, rows)


def train_rules(rng, size, direction):
    nested = bool(rng.integers(2))
    width = int(rng.choice(NEST_WIDTHS if nested else FLAT_WIDTHS))
    bank = layouts(width, nested)
    forms = instantiate(rng, bank[rng.integers(len(bank), size=size)])
    return forms, np.full(size, NEST) if nested else direction


def wrap(lines, forms):
    # Outermost prefixes come first. Each suffix follows its enclosed expression.
    size, n, width = lines.shape
    hole = (forms == INNER).argmax(axis=1)[:, None]
    expr = np.full((size, 1), INPUT)
    row = np.arange(size)[:, None]
    for layer in range(n):
        cols = np.arange(expr.shape[1] + width - 1)[None, :]
        inner = cols - hole
        expanded = np.where(cols < hole, cols, cols - expr.shape[1] + 1)
        body = lines[:, layer][row, expanded.clip(0, width - 1)]
        expr = np.where(
            (inner >= 0) & (inner < expr.shape[1]),
            expr[row, inner.clip(0, expr.shape[1] - 1)],
            body,
        )
    return expr
