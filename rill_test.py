"""A hand-written reference runtime and an independent check on the fixed Rill manual."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from evaluate import decode, load, lookup
from play import read_manual
from world import NUM, OP, OPS, TASK, excluded, render


def rill(source, data):
    # Independent parser for one concrete language. The input is untrusted data.
    words = source.split()
    if words[0] != "write" or words[-1] != "end" or len(words) not in (14, 20, 26):
        raise ValueError("program length")
    reverse_program = []
    output = list(data)
    for i in reversed(range(1, len(words) - 1, 6)):
        line = " ".join(words[i : i + 6])
        match = re.fullmatch(r"([a-z]{2}) \( ([a-z]{2}) ([1-8]) \) ;", line)
        if not match:
            raise ValueError("syntax")
        suffix, prefix, literal = match.groups()
        k = int(literal)
        name = prefix + suffix
        # This independent test suite uses a subset of the instructions.
        if name == "lain":
            output = [v + k for v in output]
            verb = "add"
        elif name == "giat":
            output = [v * k for v in output]
            verb = "multiply"
        elif name == "boex":
            output = [v - k for v in output]
            verb = "subtract"
        elif name == "keos":
            for _ in range(k):
                output = output[1:] + output[:1]
            verb = "rotate"
        elif name == "mieh":
            output = output[:k]
            verb = "take"
        elif name == "doax":
            output.append(k)
            verb = "append"
        else:
            raise ValueError("instruction outside test subset")
        reverse_program.extend([verb, literal])
    return " ".join(reverse_program), output


@torch.inference_mode()
def run(checkpoint, dest, seed):
    model, _ = load(checkpoint)
    lex, form, order = read_manual(Path(__file__).with_name("rill.txt"))
    assert excluded(form.tolist()) and np.all((lex[:, 0] - lex[:, 1]) % 4 == 0)
    rng = np.random.default_rng(seed)
    verbs = [
        OPS.index(op) + OP
        for op in ("add", "multiply", "subtract", "rotate", "take", "append")
    ]
    size = 128
    totals = {}
    with dest.open("x", encoding="utf8") as file:
        for n in (2, 3, 4):
            tasks = np.empty((size, n, 2), dtype=np.int64)
            for goal in tasks:
                goal[:, 0] = rng.choice(verbs, n, replace=False)
                goal[:, 1] = rng.integers(NUM, NUM + 8, n)
            if n == 3:
                tasks[0] = [[OP + 1, NUM + 2], [OP, NUM + 1], [OP + 4, NUM + 2]]
            prompts = np.column_stack([np.full(size, TASK), tasks.reshape(size, -1)])
            q = decode(model, prompts, n + 2)
            tables = np.broadcast_to(lex, (size, *lex.shape))
            docs, _ = lookup(q, tables, [form] * size, [order] * size, rng, False)
            output = decode(model, np.column_stack((prompts, q, docs)), 9 * n + 3)
            count = 0
            for i in range(size):
                source = render(output[i, 3 * n + 1 :])
                goal = render(tasks[i].flatten())
                try:
                    parsed, result = rill(source, [4, 2, 7, 1])
                except ValueError as exc:
                    parsed, result = str(exc), None
                count += parsed == goal
                record = {
                    "goal": goal,
                    "query": render(q[i]),
                    "manual": render(docs[i]),
                    "bindings": render(output[i, : 3 * n + 1]),
                    "program": source,
                    "interpreted": parsed,
                    "result": result,
                    "exact": parsed == goal,
                }
                print(json.dumps(record), file=file)
                if i == 0:
                    print(record)
            totals[n] = count
    print("Exact per 128", totals)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--seed", type=int, required=True)
    run(**vars(ap.parse_args()))
