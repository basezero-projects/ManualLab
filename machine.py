"""Bounded integer-list interpreter. Generated text is never passed to a host runtime."""

from world import CODE, END, FWD, NUM, OP, OPS, REV, A, B, K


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


def parse(tokens, lex, form, direction):
    if not tokens or tokens[0] != CODE or END not in tokens:
        raise ValueError("expected program")
    body = tokens[1 : tokens.index(END)]
    if not body or len(body) % len(form) or len(body) > 4 * len(form):
        raise ValueError("bad instruction count")
    verbs = {tuple(pair): i + OP for i, pair in enumerate(lex)}
    result = []
    for i in range(0, len(body), len(form)):
        line = body[i : i + len(form)]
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
    if direction not in (FWD, REV):
        raise ValueError("unknown order")
    return result if direction == FWD else result[::-1]


def execute(program, values):
    for verb, arg in program:
        values = step(values, OPS[int(verb) - OP], int(arg) - NUM + 1)
    return values


def check(tokens, tasks, lex, form, direction, probes):
    try:
        parsed = parse(tokens, lex, form, direction)
    except ValueError:
        return False, False, False
    passed = all(execute(parsed, sample) == execute(tasks, sample) for sample in probes)
    return True, passed, parsed == tasks
