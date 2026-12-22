"""Bounded integer-list interpreter. Generated text is never passed to a host runtime."""

from world import CODE, END, FWD, INNER, INPUT, NEST, NUM, OP, OPS, REV, A, B, K


def step(values, verb, k):
    if verb == "add":
        return [x + k for x in values]
    if verb == "subtract":
        return [x - k for x in values]
    if verb == "multiply":
        return [x * k for x in values]
    if verb == "rotate":
        i = k % max(len(values), 1)
        return values[i:] + values[:i]
    if verb == "take":
        return values[:k]
    if verb == "drop":
        return values[k:]
    if verb == "repeat":
        return values * k
    if verb == "append":
        return values + [k]
    if verb == "prepend":
        return [k] + values
    if verb == "mod":
        return [x % k for x in values]
    if verb == "clip":
        return [min(x, k) for x in values]
    if verb == "floor":
        return [max(x, k) for x in values]
    if verb == "remove":
        return [x for x in values if x != k]
    if verb == "count":
        return [values.count(k)]
    if verb == "above":
        return [x for x in values if x > k]
    if verb == "below":
        return [x for x in values if x < k]
    raise ValueError(verb)


def instructions(body, form, direction, limit=4):
    if direction == NEST:
        hole = form.index(INNER)
        suffix = len(form) - hole - 1
        outer = []
        while body != [INPUT]:
            if len(outer) == limit or len(body) < len(form):
                raise ValueError("unclosed expression")
            stop = len(body) - suffix
            outer.append(body[:hole] + [INNER] + body[stop:])
            body = body[hole:stop]
        if not outer:
            raise ValueError("empty program")
        return outer[::-1]
    if direction not in (FWD, REV):
        raise ValueError("unknown order")
    if not body or len(body) % len(form) or len(body) > limit * len(form):
        raise ValueError("bad instruction count")
    lines = [body[i : i + len(form)] for i in range(0, len(body), len(form))]
    return lines if direction == FWD else lines[::-1]


def parse(tokens, lex, form, direction, *, limit=4):
    if not tokens or tokens[0] != CODE or END not in tokens:
        raise ValueError("expected program")
    body = tokens[1 : tokens.index(END)]
    verbs = {tuple(pair): i + OP for i, pair in enumerate(lex)}
    result = []
    for line in instructions(body, form, direction, limit):
        fields = {}
        for word, rule in zip(line, form):
            if rule in (A, B, K):
                fields[rule] = word
            elif word != rule:
                raise ValueError("invalid punctuation")
        verb = verbs.get((fields[A], fields[B]))
        if verb is None or not NUM <= fields[K] < NUM + 8:
            raise ValueError("unknown command or argument")
        result.append([verb, fields[K]])
    return result


def execute(program, values, *, max_items=None):
    for verb, arg in program:
        values = step(values, OPS[int(verb) - OP], int(arg) - NUM + 1)
        if max_items is not None and len(values) > max_items:
            raise OverflowError("list budget exceeded")
    return values


def check(tokens, tasks, lex, form, direction, probes, *, limit=4):
    try:
        parsed = parse(tokens, lex, form, direction, limit=limit)
    except ValueError:
        return False, False, False
    try:
        passed = all(
            execute(parsed, sample, max_items=65536)
            == execute(tasks, sample, max_items=65536)
            for sample in probes
        )
    except OverflowError:
        passed = False
    return True, passed, parsed == tasks
