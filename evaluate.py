"""Greedy generation from goals, followed by actual manual lookups and VM execution."""

import argparse
import hashlib
import json
import secrets
import time
from pathlib import Path

import numpy as np
import torch

from machine import check, execute
from net import Model
from world import BLANK, DOC, FIND, FWD, OP, OPS, REV, TASK, K, generate, render


def sample_worlds(seed, size, n, mode):
    rng = np.random.default_rng(seed)
    tasks, lex, form, direction = generate(
        rng,
        size,
        n,
        novel=mode not in ("familiar", "spelling_only"),
        fresh_pairs=mode not in ("familiar", "syntax_only"),
    )
    if mode == "moved_delimiter":
        # No training template puts the argument in the last slot.
        for line in form:
            j = list(line).index(K)
            line[j], line[-1] = line[-1], line[j]
    if mode == "repeated_verb":
        tasks[:, -1, 0] = tasks[:, 0, 0]
    if mode == "paired":
        lex = np.roll(lex, 1, axis=1)
        direction = FWD + REV - direction
    return tasks, lex, form, direction


def lookup(queries, lex, form, direction, rng, blank):
    size, n = queries.shape[0], queries.shape[1] - 2
    start = 1 + len(form[0])
    manuals = np.full((size, start + 3 * n), BLANK, dtype=np.int64)
    requested = np.zeros(size, dtype=bool)
    for i, q in enumerate(queries):
        if (
            q[0] != FIND
            or q[-1] != DOC
            or not all(OP <= v < OP + len(OPS) for v in q[1:-1])
        ):
            continue
        requested[i] = True
        order = rng.permutation(q[1:-1])
        if not blank:
            manuals[i, 0] = direction[i]
            manuals[i, 1:start] = form[i]
            for j, v in enumerate(order):
                manuals[i, start + j * 3 : start + 3 + j * 3] = v, *lex[i, v - OP]
    return manuals, requested


def decode(model, prompt, count):
    ids = torch.as_tensor(prompt, device="cuda")
    start = ids.shape[1]
    for _ in range(count):
        next_id = model(ids)[:, -1].argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_id], dim=1)
    return ids[:, start:].cpu().numpy()


@torch.inference_mode()
def trial(model, seed, size, n, mode):
    rng = np.random.default_rng(seed + 991)
    tasks, lex, form, direction = sample_worlds(seed, size, n, mode)
    prompt = np.column_stack([np.full(size, TASK), tasks.reshape(size, -1)])
    # The only material provided to the model here is the task. The request
    # slot count and response window are fixed by the protocol.
    q = decode(model, prompt, n + 2)
    supplied = np.roll(lex, 1, axis=1) if mode == "wrong_manual" else lex
    manuals, valid_request = lookup(q, supplied, form, direction, rng, mode == "blank")
    output = decode(model, np.column_stack([prompt, q, manuals]), 9 * n + 3)
    scratch, code = output[:, : 3 * n + 1], output[:, 3 * n + 1 :]
    probes = [[], [-5, 0, 6, 3, 11, 1, 4, 8, 2], list(range(15))]
    probes += [rng.integers(-9, 19, size=i).tolist() for i in (1, 3, 6, 10, 15)]
    results = []
    for i in range(size):
        goal = tasks[i].tolist()
        out = code[i].tolist()
        ok, passed, exact = check(
            out, goal, lex[i].tolist(), form[i].tolist(), direction[i], probes
        )
        queried = valid_request[i] and sorted(q[i, 1:-1]) == sorted(tasks[i, :, 0])
        record = {
            "id": i,
            "goal": render(tasks[i].flatten()),
            "query": render(q[i]),
            "response": render(manuals[i]),
            "bindings": render(scratch[i]),
            "generated": render(out),
            "requested": bool(queried),
            "parsed": ok,
            "passed": passed,
            "exact": exact,
        }
        if exact and mode == "novel":
            sample = probes[1]
            record.update(
                input=sample,
                result=execute(goal, sample),
                lexicon={op: render(pair) for op, pair in zip(OPS, lex[i])},
                syntax=render(form[i]),
                direction=render([direction[i]]),
            )
        results.append(record)
    return results


def load(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = Model(passes=saved["meta"].get("passes", 1))
    model.load_state_dict(saved["model"])
    return model.eval().cuda().bfloat16(), saved


def evaluate(checkpoint, dest, size, seed):
    dest.mkdir(exist_ok=False, parents=True)
    start = time.perf_counter()
    model, saved = load(checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if seed is None:
        seed = secrets.randbits(48)
    summary = {
        "seed": seed,
        "sha256": digest,
        "meta": saved["meta"],
        "training": saved["stats"],
        "per_length": size,
        "probes": 8,
        "results": {},
    }
    print("Frozen model", digest, "test seed", seed, flush=True)
    modes = [
        "familiar",
        "spelling_only",
        "syntax_only",
        "novel",
        "paired",
        "blank",
        "wrong_manual",
        "moved_delimiter",
        "repeated_verb",
    ]
    base = {}
    for mode in modes:
        totals = {"requested": 0, "parsed": 0, "passed": 0, "exact": 0, "total": 0}
        with (dest / (mode + ".jsonl")).open("x", encoding="utf8") as f:
            for n in (2, 3, 4):
                records = trial(model, seed + n, size, n, mode)
                for row in records:
                    row["n"] = n
                    print(json.dumps(row), file=f)
                    for key in ("requested", "parsed", "passed", "exact"):
                        totals[key] += int(row[key])
                    totals["total"] += 1
                    key = n, row["id"]
                    if mode == "novel":
                        base[key] = row
                    if mode == "paired":
                        old = base[key]
                        assert old["goal"] == row["goal"]
                        both = (
                            old["exact"]
                            and row["exact"]
                            and old["generated"] != row["generated"]
                        )
                        totals["both_exact_changed"] = totals.get(
                            "both_exact_changed", 0
                        ) + int(both)
        summary["results"][mode] = totals
        print(mode, totals, flush=True)
    summary["seconds"] = round(time.perf_counter() - start, 2)
    (dest / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int)
    evaluate(**vars(ap.parse_args()))
