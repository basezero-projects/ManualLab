"""Experiments 003B and C. Compare fresh generation and verified reuse."""

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from evaluate import decode
from evaluate_repeat import SIZE, finish, record, start
from evaluate_syntax import MODES, SEED, cases, probes
from machine import check
from procedures import MAX_OUTPUT, describe, translate
from skill_bank import reload_bank, save
from world import CODE, DOC, END, NUM, OP, OPS, generate, render

LONG = (8, 16, 32, 100)
FAMILIES = ("novel", "nested_new", "bare")


@dataclass
class Task:
    i: int
    goal: list
    lex: list
    rule: tuple
    shown: tuple


def jobs(mode, n):
    tasks, lex, groups = cases(SEED, SIZE, min(4, n), mode)
    if n > 4:
        rng = np.random.default_rng(SEED + 4000 + n)
        _, lex, _, _ = generate(rng, SIZE, 2, fresh_pairs=True)
        verbs = rng.integers(OP, OP + len(OPS), (SIZE, n))
        args = rng.integers(NUM, NUM + 8, (SIZE, n))
        # Repeat remains a real operation. Limit amplification even for 100 steps.
        repeat = verbs == OP + OPS.index("repeat")
        args[repeat] = np.where(np.cumsum(repeat, axis=1)[repeat] <= 2, NUM + 1, NUM)
        tasks = np.stack((verbs, args), axis=2)
    result = []
    for ids, truth, shown, orders in groups:
        for i, form, doc, order in zip(ids, truth, shown, orders, strict=True):
            result.append(
                Task(
                    int(i),
                    tasks[i].tolist(),
                    lex[i].tolist(),
                    (int(order), *form.tolist()),
                    (int(order), *doc.tolist()),
                )
            )
    return result


@torch.inference_mode()
def compile_batch(model, rules):
    by_width = defaultdict(list)
    for i, rule in enumerate(rules):
        by_width[len(rule)].append(i)
    out = [[] for _ in rules]
    for group in by_width.values():
        for start_index in range(0, len(group), SIZE):
            ids = group[start_index : start_index + SIZE]
            prompt = np.array([[DOC, *rules[i], CODE] for i in ids])
            preds = decode(model, prompt, MAX_OUTPUT)
            for i, p in zip(ids, preds.tolist(), strict=True):
                out[i] = p[: p.index(END) + 1] if END in p else p
    return out


def run_batch(tasks, tests, *, model=None, bank=None):
    if (model is None) == (bank is None):
        raise ValueError("Choose one procedure source")
    start_time = perf_counter()
    if bank is None:
        programs = compile_batch(model, [t.shown for t in tasks])
    else:
        programs = [bank.get(t.shown, []) for t in tasks]
    middle = perf_counter()
    codes = [translate(p, t.goal, t.lex) for t, p in zip(tasks, programs, strict=True)]
    elapsed = (middle - start_time, perf_counter() - middle)
    rows = []
    for t, p, code in zip(tasks, programs, codes, strict=True):
        n = len(t.goal)
        parsed, passed, exact = check(
            code, t.goal, t.lex, list(t.rule[1:]), t.rule[0], tests, limit=max(n, 4)
        )
        row = {
            "n": n,
            "id": t.i,
            "code": render(code),
            "parsed": parsed,
            "passed": passed,
            "exact": exact,
        }
        if bank is not None:
            row["hit"] = bool(p)
        else:
            verbs = sorted({v for v, _ in t.goal})
            row.update(
                goal=render(np.ravel(t.goal)),
                rule=render(t.rule),
                shown=render(t.shown),
                glossary={render([v]): render(t.lex[v - OP]) for v in verbs},
                procedure=describe(p),
            )
        rows.append(row)
    return rows, elapsed


def build_bank(model, folder):
    rules = list(dict.fromkeys(t.shown for mode in FAMILIES for t in jobs(mode, 4)))
    path = folder / "skills.json"
    before = perf_counter()
    candidates = dict(zip(rules, compile_batch(model, rules), strict=True))
    after_gpu = perf_counter()
    save(path, candidates)
    saved = perf_counter()
    bank = reload_bank(path)
    loaded = perf_counter()
    with (folder / "admission.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for rule, p in candidates.items():
            print(
                json.dumps(
                    {
                        "rule": render(rule),
                        "procedure": describe(p),
                        "accepted": rule in bank,
                    }
                ),
                file=f,
            )
    changed = [(*r[:-2], r[-1], r[-2]) for r in rules]
    unused = set(changed) - set(rules)
    if not unused or any(r in bank for r in unused):
        raise ValueError("Unexpected cache alias")
    # Read corruption through the same loader, without altering the persisted bank.
    with TemporaryDirectory(dir=folder) as scratch:
        damaged = Path(scratch) / "corrupt.json"
        damaged.write_text(json.dumps({render(rules[0]): [END]}), encoding="utf8")
        try:
            reload_bank(damaged)
        except ValueError:
            rejected = True
        else:
            raise ValueError("Truncated instruction accepted")
    return bank, {
        "candidates": len(candidates),
        "accepted": len(bank),
        "bytes": path.stat().st_size,
        "changed_key_misses": len(unused),
        "corrupt_rejected": rejected,
        "compile_ms": round(1000 * (after_gpu - before), 3),
        "verify_write_ms": round(1000 * (saved - after_gpu), 3),
        "reload_check_ms": round(1000 * (loaded - saved), 3),
    }


def evaluate(checkpoint, dest):
    model, summary = start(checkpoint, dest, "003b")
    results = summary["results"]
    for mode in MODES:
        rows = []
        for n in (2, 3, 4):
            # Experiment 002 shuffled one n-entry manual per row before sampling probes.
            rng = np.random.default_rng(SEED + 991 + n)
            for _ in range(SIZE):
                rng.permutation(n)
            tests = probes(rng)
            batch, _ = run_batch(jobs(mode, n), tests, model=model)
            rows.extend(batch)
        results[mode] = record(dest, mode, rows, (2, 3, 4))
    # No long tasks or test outputs are used to decide what enters the cache.
    bank, summary["cache"] = build_bank(model, dest)
    timing = {}
    for mode in FAMILIES:
        raw = []
        warm = []
        for n in LONG:
            tasks = jobs(mode, n)
            tests = probes(np.random.default_rng(SEED + 991 + n))
            fresh, uncached = run_batch(tasks, tests, model=model)
            reused, cached = run_batch(tasks, tests, bank=bank)
            raw.extend(fresh)
            warm.extend(reused)
            timing[f"{mode}_{n}"] = {
                k: round(v * 1000, 3)
                for k, v in zip(
                    ("decode_ms", "emit_ms", "lookup_ms", "warm_emit_ms"),
                    (*uncached, *cached),
                    strict=True,
                )
            }
        results["long_" + mode] = record(dest, "long_" + mode, raw, LONG)
        results["reuse_" + mode] = record(dest, "reuse_" + mode, warm, LONG)
    summary["timing"] = timing
    finish(dest, summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("dest", type=Path)
    evaluate(**vars(cli.parse_args()))
