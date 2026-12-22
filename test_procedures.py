import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from evaluate_skills import FAMILIES, jobs, run_batch
from machine import execute, parse
from net import Model
from procedures import LEFT, RIGHT, demonstrations, emit
from skill_bank import accepts, reload_bank, save
from syntax import HELD_SIX, held_nested, shape
from world import CODE, END, FWD, INNER, INPUT, NEST, NUM, OP, REV, A, B, K

BARE = (NEST, K, INNER, A, B)
PROGRAM = [INPUT, LEFT, K, RIGHT, A, RIGHT, B, END]


class ProcedureTests(unittest.TestCase):
    def test_recurrence_reuses_three_layers(self):
        model = Model(passes=2)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 20102400)
        counts = []
        for i, layer in enumerate(model.layers):
            layer.register_forward_hook(lambda _m, _x, _y, j=i: counts.append(j))
        with torch.no_grad():
            model(torch.tensor([[1, 2, 3]]))
        self.assertEqual(counts, [0, 1, 2, 3, 4, 5, 6, 4, 5, 6, 7, 8, 9, 10, 11])

    def test_teacher_and_masks(self):
        rng = np.random.default_rng(49)
        shapes = set()
        for _ in range(100):
            seq, labels = demonstrations(rng, 32)
            for row, target in zip(seq.tolist(), labels.tolist(), strict=True):
                start = row.index(CODE) + 1
                end = row.index(END) + 1
                rule = row[1 : start - 1]
                shapes.add((rule[0], len(rule) - 1))
                if rule[0] == NEST:
                    self.assertFalse(held_nested(rule[1:]))
                else:
                    self.assertNotIn(shape(rule[1:]), HELD_SIX)
                self.assertTrue(accepts(rule, row[start:end]))
                self.assertEqual(
                    target,
                    [-100] * (start - 1)
                    + row[start:end]
                    + [-100] * (len(row) - end + 1),
                )
        self.assertEqual(
            shapes,
            {
                (d, w)
                for d in (FWD, REV, NEST)
                for w in ((5, 6, 7) if d == NEST else (4, 6, 7))
            },
        )

    def test_invalid_procedures(self):
        for p in (
            [],
            [END],
            PROGRAM[:-1],
            [INPUT, LEFT, CODE, END],
            [INPUT, OP, A, END],
            PROGRAM[:-1] * 3 + [END],
        ):
            self.assertRaises(ValueError, emit, p, [])
        self.assertFalse(accepts(BARE, [INPUT, RIGHT, K, RIGHT, A, RIGHT, B, END]))
        self.assertFalse(accepts((NEST, K, A, B, A), PROGRAM))

    def test_cache_reuse_and_damage(self):
        other = (NEST, K, INNER, B, A)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            path = Path(folder) / "cache.json"
            save(path, {BARE: PROGRAM, other: PROGRAM})
            loaded = reload_bank(path)
            self.assertEqual(loaded, {BARE: PROGRAM})
            self.assertRaises(FileExistsError, save, path, {})
            path.write_text(json.dumps({"nest $n $inner $head $tail": [END]}))
            self.assertRaises(ValueError, reload_bank, path)

    def test_long_cases_and_misses(self):
        cases = [jobs(m, 100) for m in FAMILIES]
        for a, b, c in zip(*cases, strict=True):
            self.assertEqual(a.goal, b.goal)
            self.assertEqual(b.goal, c.goal)
            self.assertEqual(a.lex, c.lex)
        bare = cases[-1]
        for tasks, hit in ((bare, True), (cases[0], False)):
            rows, _ = run_batch(tasks, [[], [1, 2, 3]], bank={BARE: PROGRAM})
            self.assertEqual(len(rows), 256)
            self.assertTrue(all(r["hit"] == r["exact"] == hit for r in rows))

    def test_limits(self):
        lex = [[48, 80]]
        tokens = emit(PROGRAM, [(48, 80, NUM)] * 5)
        self.assertRaises(ValueError, parse, tokens, lex, list(BARE[1:]), NEST)
        self.assertEqual(
            parse(tokens, lex, list(BARE[1:]), NEST, limit=5), [[OP, NUM]] * 5
        )
        self.assertRaises(
            OverflowError, execute, [[OP + 6, NUM + 7]] * 6, [1], max_items=65536
        )
