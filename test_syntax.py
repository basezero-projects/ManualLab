import unittest
from pathlib import Path

import numpy as np

from evaluate_syntax import MODES, cases
from machine import parse
from play import read_manual
from syntax import HELD_SIX, NEST_WIDTHS, held_nested, layouts, shape
from verify_results import reference
from world import (
    BIND,
    CODE,
    DOC,
    END,
    FIND,
    INNER,
    INPUT,
    MARK,
    NEST,
    NUM,
    OP,
    OPS,
    TASK,
    A,
    B,
    K,
    demo,
)


class SyntaxTests(unittest.TestCase):
    def test_coil(self):
        lex, rule, direction = read_manual(Path(__file__).with_name("coil.txt"))
        self.assertEqual(direction, NEST)
        self.assertTrue(held_nested(rule.tolist()))
        program, mapping = reference(
            {
                "n": 3,
                "goal": "multiply 3 add 2 take 3",
                "rule": "nest $n ( $inner ) $head $tail",
                "manual": "nest $n ( $inner ) $head $tail add la in take mi eh multiply gi at",
            }
        )
        self.assertEqual(program, "write 3 ( 2 ( 3 ( input ) gi at ) la in ) mi eh end")
        self.assertEqual(mapping, "bind multiply gi at add la in take mi eh")
        from world import WORDS

        code = [WORDS.index(t) for t in program.split()]
        self.assertEqual(
            parse(code, lex.tolist(), rule.tolist(), direction),
            [[OP + 1, NUM + 2], [OP, NUM + 1], [OP + 4, NUM + 2]],
        )

    def test_split(self):
        self.assertEqual(len(HELD_SIX), 30)
        self.assertEqual(len(layouts(6, False)), 90)
        for w, count in zip(NEST_WIDTHS, (10, 30, 70), strict=True):
            seen = {tuple(line) for line in layouts(w, True)}
            held = {tuple(line) for line in layouts(w, True, True)}
            self.assertFalse(seen & held)
            self.assertEqual(len(held), count)
            self.assertTrue(all(held_nested(line) for line in held))
            self.assertFalse(any(held_nested(line) for line in seen))

    def test_generated_programs(self):
        rng = np.random.default_rng(720)
        observed = set()
        for n in (2, 3, 4):
            for _ in range(60):
                x, y = demo(rng, 8, n, varied=True)
                for seq, labels in zip(x.tolist(), y.tolist(), strict=True):
                    self.assertEqual(seq[0], TASK)
                    q, d, b, c, end = [
                        seq.index(token) for token in (FIND, DOC, BIND, CODE, END)
                    ]
                    for j in range(1, len(seq)):
                        self.assertEqual(
                            labels[j - 1],
                            seq[j] if q <= j <= d or b <= j <= end else -100,
                        )
                    form = seq[d + 2 : b - 3 * n]
                    direction = seq[d + 1]
                    observed.add((n, direction == NEST, len(form)))
                    if direction == NEST:
                        self.assertFalse(held_nested(form))
                    else:
                        self.assertNotIn(shape(form), HELD_SIX)
                    lex = [[-1, -1] for _ in OPS]
                    for j in range(b - 3 * n, b, 3):
                        lex[seq[j] - OP] = seq[j + 1 : j + 3]
                        self.assertNotEqual(seq[j + 1] % 4, seq[j + 2] % 4)
                    expected = [seq[i : i + 2] for i in range(1, q, 2)]
                    self.assertEqual(
                        parse(seq[c : end + 1], lex, form, direction), expected
                    )
        self.assertEqual(len(observed), 18)

    def test_asymmetric_nest(self):
        form = [K, MARK, INNER, MARK + 1, A, B]
        lex = [[48, 80], [49, 81]]
        code = [
            CODE,
            NUM + 1,
            MARK,
            NUM,
            MARK,
            INPUT,
            MARK + 1,
            48,
            80,
            MARK + 1,
            49,
            81,
            END,
        ]
        self.assertEqual(parse(code, lex, form, NEST), [[OP, NUM], [OP + 1, NUM + 1]])
        for bad in (
            code[:5] + code[6:],
            code[:-1],
            [CODE, INPUT, END],
            code[:6] + [MARK] + code[7:],
        ):
            self.assertRaises(ValueError, parse, bad, lex, form, NEST)

    def test_matched_controls(self):
        goals, tables, _ = cases(7, 12, 4, "novel")
        variants = {}
        for mode in MODES:
            tasks, lex, groups = cases(7, 12, 4, mode)
            np.testing.assert_array_equal(goals, tasks)
            np.testing.assert_array_equal(tables, lex)
            variants[mode] = [(t.tolist(), s.tolist()) for _, t, s, _ in groups]
        for base, alt, wrong in zip(
            variants["nested_new"],
            variants["alternate"],
            variants["wrong_rule"],
            strict=True,
        ):
            self.assertEqual(base[0], wrong[0])
            self.assertEqual(alt[1], wrong[1])
            for rule, other in zip(base[0], alt[0], strict=True):
                self.assertTrue(held_nested(rule))
                self.assertTrue(held_nested(other))
                self.assertNotEqual(shape(rule), shape(other))
