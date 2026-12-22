"""Experiment 003A. Compare recurrence with the same direct-writing prompts."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from evaluate import load
from evaluate_syntax import MODES, SEED, trial

SIZE = 256
PRIMARY = ("nested_new", "bare")


def record(dest, name, rows, lengths):
    keys = [(n, i) for n in lengths for i in range(SIZE)]
    assert [(r["n"], r["id"]) for r in rows] == keys
    fields = ("parsed", "passed", "exact")
    if "mapped" in rows[0]:
        fields += ("mapped",)
    if "hit" in rows[0]:
        fields += ("hit",)
    counts = {field: sum(r[field] for r in rows) for field in fields}
    counts["total"] = len(rows)
    counts["by_length"] = [
        sum(r["exact"] for r in rows if r["n"] == n) for n in lengths
    ]
    print(name, counts, flush=True)
    with (dest / f"{name}.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for row in rows:
            print(json.dumps(row, separators=(",", ":")), file=f)
    return counts


def start(checkpoint, dest, kind):
    model, saved = load(checkpoint)
    if saved["meta"]["experiment"] != kind:
        raise ValueError(f"Expected the {kind} checkpoint")
    dest.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(checkpoint.parent / "metrics.jsonl", dest / "metrics.jsonl")
    return model, {
        "seed": SEED,
        "per_length": SIZE,
        "probes": 8,
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "meta": saved["meta"],
        "training": saved["stats"],
        "results": {},
    }


def finish(dest, summary):
    (dest / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf8", newline="\n"
    )


def evaluate(checkpoint, baseline, dest):
    model, summary = start(checkpoint, dest, "003a")
    results = summary["results"]
    for passes in (2, 1, 3):
        model.passes = passes
        for mode in MODES if passes == 2 else PRIMARY:
            name = mode if passes == 2 else f"pass{passes}_{mode}"
            lengths = (2, 3, 4)
            rows = [r for n in lengths for r in trial(model, SEED, SIZE, n, mode)]
            results[name] = record(dest, name, rows, lengths)
    model.passes = 2
    old, saved = load(baseline)
    if saved["meta"]["experiment"] != "002":
        raise ValueError("Expected the 002 baseline")
    summary["baseline_sha256"] = hashlib.sha256(baseline.read_bytes()).hexdigest()
    for name, net in (("baseline_five", old), ("recurrent_five", model)):
        results[name] = record(
            dest, name, list(trial(net, SEED, SIZE, 5, "bare")), (5,)
        )
    finish(dest, summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("baseline", type=Path)
    cli.add_argument("dest", type=Path)
    evaluate(**vars(cli.parse_args()))
