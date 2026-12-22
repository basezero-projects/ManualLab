"""Check local checkpoint identities and replay selected public predictions on CUDA."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluate import load
from evaluate_repeat import SIZE
from evaluate_skills import compile_batch, jobs, run_batch
from evaluate_syntax import SEED, probes, trial
from procedures import describe
from skill_bank import reload_bank
from verify_results import read_rows, require


def checkpoint(path, folder):
    summary = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    require(
        hashlib.sha256(path.read_bytes()).hexdigest() == summary["sha256"], path.name
    )
    model, _ = load(path)
    return model


def replay(recurrent, compiler):
    root = Path(__file__).parent / "experiments" / "003"
    a = root / "repeat"
    b = root / "skills"
    model = checkpoint(recurrent, a)
    saved = read_rows(a / "bare.jsonl")
    require(
        list(trial(model, SEED, SIZE, 4, "bare")) == saved[-SIZE:], "recurrent replay"
    )
    compiler_model = checkpoint(compiler, b)
    tasks = jobs("nested_new", 4)
    programs = compile_batch(compiler_model, [t.shown for t in tasks])
    saved = read_rows(b / "nested_new.jsonl")[-SIZE:]
    require(
        [describe(p) for p in programs] == [r["procedure"] for r in saved],
        "compiler replay",
    )
    bank = reload_bank(b / "skills.json")
    for mode in ("novel", "nested_new", "bare"):
        tests = probes(np.random.default_rng(SEED + 1091))
        warm, _ = run_batch(jobs(mode, 100), tests, bank=bank)
        require(warm == read_rows(b / f"reuse_{mode}.jsonl")[-SIZE:], mode)
    print("Both checkpoints and all 768 long cache requests matched.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("recurrent", type=Path)
    cli.add_argument("compiler", type=Path)
    replay(**vars(cli.parse_args()))
