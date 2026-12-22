"""Generate declarative list-processing manuals, tasks and demonstrations."""

from itertools import permutations

import numpy as np

PAD, TASK, FIND, DOC, FWD, REV, CODE, END, A, B, K, BLANK = range(12)
OPS = [
    "add",
    "multiply",
    "subtract",
    "rotate",
    "take",
    "drop",
    "repeat",
    "append",
    "prepend",
    "mod",
    "clip",
    "floor",
    "remove",
    "count",
    "above",
    "below",
]
OP, NUM, FIRST, SECOND, MARK = 16, 32, 48, 80, 112
VOCAB, LENGTH, BIND = 128, 80, 12
NEST, INNER, INPUT = 13, 14, 15
WORDS = [
    "_",
    "task",
    "lookup",
    "manual",
    "forward",
    "backward",
    "write",
    "end",
    "$head",
    "$tail",
    "$n",
    "?",
    "bind",
    "nest",
    "$inner",
    "input",
] + OPS
WORDS += [str(i + 1) for i in range(16)]
WORDS += [c + v for c in "bdgklmpr" for v in "aeio"]
WORDS += [v + c for v in "aeio" for c in "fghlnstx"]
WORDS += list("()[]{}|:;,+!%=~@")
assert len(set(WORDS)) == VOCAB


def render(seq):
    return " ".join(WORDS[x] for x in seq)


def excluded(order):
    # Reserve a full set of slot relationships. Each role still occurs in every
    # absolute position in training. The two punctuation tokens are arbitrary.
    return (order.index(K) - order.index(A)) % 5 == 1


def patterns(novel):
    return np.array(
        [
            p
            for p in permutations([A, B, K, MARK, MARK + 1])
            if excluded(p) == novel and p.index(MARK) < p.index(MARK + 1)
        ]
    )


SEEN, NEW = patterns(False), patterns(True)


def generate(rng, size, n, novel=False, fresh_pairs=False):
    """One language per row. Every verb has a distinct two-part spelling."""

    def perm(width, count):
        return rng.random((size, width)).argsort(axis=1)[:, :count]

    heads = perm(32, len(OPS))
    offset = 0 if fresh_pairs else rng.integers(1, 4, heads.shape)
    tails = 4 * rng.integers(0, 8, heads.shape) + (heads + offset) % 4
    lex = np.stack((heads + FIRST, tails + SECOND), axis=2)
    grammar = NEW if novel else SEEN
    forms = grammar[rng.integers(len(grammar), size=size)].copy()
    marks = perm(16, 3) + MARK
    slots = forms.copy()
    for col in range(2):
        forms = np.where(slots == MARK + col, marks[:, col, None], forms)
    form = np.column_stack([forms, marks[:, 2]])
    direction = rng.integers(FWD, REV + 1, size)
    verbs = perm(len(OPS), n) + OP
    args = rng.integers(NUM, NUM + 8, (size, n))
    tasks = np.stack((verbs, args), axis=2)
    return tasks, lex, form, direction


def demo(rng, size, n, *, varied=False):
    tasks, lex, form, direction = generate(rng, size, n)
    if varied:
        from syntax import train_rules

        form, direction = train_rules(rng, size, direction)
    row = np.arange(size)[:, None]
    verbs = tasks[:, :, 0]
    spelling = lex[row, verbs - OP]
    bindings = np.concatenate([verbs[:, :, None], spelling], axis=2)
    refs = bindings[row, rng.random((size, n)).argsort(axis=1)]
    line = form[:, None, :]
    code = np.where(line == A, spelling[:, :, :1], line)
    code = np.where(line == B, spelling[:, :, 1:], code)
    code = np.where(line == K, tasks[:, :, 1:], code)
    code = np.where((direction == REV)[:, None, None], code[:, ::-1], code)
    if direction[0] == NEST:
        from syntax import wrap

        code = wrap(code, form)
    seq = np.zeros((size, LENGTH + 1), dtype=np.int64)
    targets = np.full_like(seq, -100)
    pos = 0
    for chunk, learn in [
        (TASK, False),
        (tasks, False),
        (FIND, True),
        (verbs, True),
        (DOC, True),
        (direction, False),
        (form, False),
        (refs, False),
        (BIND, True),
        (bindings, True),
        (CODE, True),
        (code, True),
        (END, True),
    ]:
        chunk = (
            np.broadcast_to(chunk, (size, 1))
            if np.isscalar(chunk)
            else chunk.reshape(size, -1)
        )
        stop = pos + chunk.shape[1]
        seq[:, pos:stop] = chunk
        if learn:
            targets[:, pos:stop] = chunk
        pos = stop
    assert pos <= LENGTH + 1
    return np.stack([seq[:, :-1], targets[:, 1:]])
