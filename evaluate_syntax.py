"""Matched single-attempt syntax transfer and documentation controls for Experiment 002."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from evaluate import decode, load, lookup, sample_worlds
from machine import check
from syntax import instantiate, layouts
from world import BIND, BLANK, END, INNER, LENGTH, NEST, OP, TASK, A, B, K, render

SEED = 151102581899190
MODES = (
    "novel",
    "moved_delimiter",
    "flat_five",
    "nested_seen",
    "nested_new",
    "alternate",
    "no_rule",
    "wrong_rule",
    "bare",
)


def rule_groups(rng, flat, directions, mode):
    indices = np.arange(len(flat))
    if mode in ("novel", "moved_delimiter"):
        yield indices, flat, flat, directions
        return
    if mode == "flat_five":
        pool = layouts(5, False)
        forms = instantiate(rng, pool[rng.integers(len(pool), size=len(flat))])
        yield indices, forms, forms, directions
        return
    if mode == "bare":
        forms = np.tile([K, INNER, A, B], (len(flat), 1))
        yield indices, forms, forms, np.full(len(flat), NEST)
        return
    for width, ids in enumerate(np.array_split(indices, 3), start=5):
        bank = layouts(width, True, mode != "nested_seen")
        picks = rng.integers(len(bank), size=len(ids))
        other = (picks + rng.integers(1, len(bank), size=len(ids))) % len(bank)
        base = instantiate(rng, bank[picks])
        alt = instantiate(rng, bank[other])
        truth = alt if mode == "alternate" else base
        shown = alt if mode in ("alternate", "wrong_rule") else base
        if mode == "no_rule":
            shown = np.full_like(base, BLANK)
        yield ids, truth, shown, np.full(len(ids), NEST)


def cases(seed, size, n, mode):
    kind = "moved_delimiter" if mode == "moved_delimiter" else "novel"
    tasks, lex, flat, directions = sample_worlds(seed + n, size, n, kind)
    groups = rule_groups(np.random.default_rng(seed + 100 + n), flat, directions, mode)
    return tasks, lex, groups


def probes(rng):
    fixed = [[], [-5, 0, 6, 3, 11, 1, 4, 8, 2], list(range(15))]
    return fixed + [rng.integers(-9, 19, size=i).tolist() for i in (1, 3, 6, 10, 15)]


def score(goal, lex, form, direction, tests, query, manual, mapping, code):
    if END in code:
        code = code[: code.index(END) + 1]
    valid, passed, exact = check(
        code, goal, lex, form, direction, tests, limit=max(4, len(goal))
    )
    expected = [BIND]
    for v, _ in goal:
        expected.extend([v, *lex[v - OP]])
    return {
        "goal": render(np.ravel(goal)),
        "query": render(query),
        "manual": render(manual),
        "rule": render([direction, *form]),
        "mapping": render(mapping),
        "code": render(code),
        "mapped": mapping == expected,
        "parsed": valid,
        "passed": passed,
        "exact": exact,
    }


@torch.inference_mode()
def trial(model, seed, size, n, mode):
    tasks, lex, groups = cases(seed, size, n, mode)
    prompt = np.column_stack([np.full(size, TASK), tasks.reshape(size, -1)])
    queries = decode(model, prompt, n + 2)
    rng = np.random.default_rng(seed + n + 991)
    pending = []
    for ids, truth, shown, directions in groups:
        manuals, _ = lookup(queries[ids], lex[ids], shown, directions, rng, False)
        context = np.column_stack((prompt[ids], queries[ids], manuals))
        # Same decode allowance regardless of syntax. No oracle code length.
        outputs = decode(model, context, min(10 * n + 3, LENGTH + 1 - context.shape[1]))
        for i, form, direction, doc, raw in zip(
            ids, truth, directions, manuals, outputs, strict=True
        ):
            pending.append(
                (int(i), form.tolist(), int(direction), doc.tolist(), raw.tolist())
            )
    tests = probes(rng)
    for i, form, direction, manual, out in pending:
        yield {
            "n": n,
            "id": i,
            **(
                {"glossary": {render([v]): render(lex[i, v - OP]) for v, _ in tasks[i]}}
                if n > 4
                else {}
            ),
            **score(
                tasks[i].tolist(),
                lex[i].tolist(),
                form,
                direction,
                tests,
                queries[i].tolist(),
                manual,
                out[: 3 * n + 1],
                out[3 * n + 1 :],
            ),
        }


def evaluate(checkpoint, dest, seed=SEED, size=256):
    if size < 3:
        raise ValueError("Use at least three samples per length")
    model, saved = load(checkpoint)
    dest.mkdir(parents=True, exist_ok=False)
    summary = {
        "seed": seed,
        "per_length": size,
        "probes": 8,
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "meta": saved["meta"],
        "training": saved["stats"],
        "results": {},
    }
    for mode in MODES:
        rows = [r for n in (2, 3, 4) for r in trial(model, seed, size, n, mode)]
        stats = {
            key: sum(r[key] for r in rows)
            for key in ("mapped", "parsed", "passed", "exact")
        }
        stats["total"] = len(rows)
        stats["by_length"] = [
            sum(r["exact"] for r in rows if r["n"] == n) for n in (2, 3, 4)
        ]
        summary["results"][mode] = stats
        print(mode, stats, flush=True)
        with (dest / f"{mode}.jsonl").open("x", encoding="utf8") as f:
            for row in rows:
                print(json.dumps(row), file=f)
    (dest / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--seed", type=int, default=SEED)
    cli.add_argument("--size", type=int, default=256)
    evaluate(**vars(cli.parse_args()))
