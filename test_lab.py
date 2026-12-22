import unittest
from pathlib import Path

import numpy as np

from evaluate import lookup, sample_worlds
from machine import check, execute, parse, step
from play import read_manual
from rill_test import rill
from world import (
    BIND,
    BLANK,
    CODE,
    DOC,
    END,
    FIND,
    FWD,
    MARK,
    NEW,
    NUM,
    OP,
    OPS,
    REV,
    SEEN,
    TASK,
    A,
    B,
    K,
    demo,
    excluded,
    generate,
)


class TestLab(unittest.TestCase):
    def test_handwritten_language(self):
        lex, form, direction = read_manual(Path(__file__).with_name("rill.txt"))
        self.assertTrue(excluded(form.tolist()))
        self.assertEqual(direction, REV)
        self.assertTrue(np.all((lex[:, 0] - lex[:, 1]) % 4 == 0))
        code = "write eh ( mi 3 ) ; in ( la 2 ) ; at ( gi 3 ) ; end"
        goal, result = rill(code, [4, 2, 7, 1])
        self.assertEqual(goal, "multiply 3 add 2 take 3")
        self.assertEqual(result, [14, 8, 23])
        self.assertRaises(ValueError, rill, code.replace("at", "xx"), [1])
        self.assertRaises(ValueError, rill, code.replace("(", "["), [1])

    def test_split(self):
        self.assertEqual((len(SEEN), len(NEW)), (45, 15))
        for novel in (False, True):
            _, lex, forms, _ = generate(
                np.random.default_rng(812), 512, 4, novel, novel
            )
            self.assertTrue(np.all(((lex[:, :, 0] - lex[:, :, 1]) % 4 == 0) == novel))
            for form in forms:
                self.assertEqual(excluded(list(form)), novel)
                self.assertEqual(sorted(x for x in form if x < MARK), [A, B, K])
                self.assertEqual(len(set(form)), 6)

    def test_training_masks_and_interpreter_agree(self):
        for n in (2, 3, 4):
            inp, target = demo(np.random.default_rng(51), 200, n)
            for x, y in zip(inp.tolist(), target.tolist()):
                self.assertEqual(x[0], TASK)
                query, manual, program, end = [
                    x.index(i) for i in (FIND, DOC, CODE, END)
                ]
                for j in range(1, len(x)):
                    label = (
                        x[j]
                        if query <= j <= manual or x.index(BIND) <= j <= end
                        else -100
                    )
                    self.assertEqual(y[j - 1], label)
                goal = [x[j : j + 2] for j in range(1, query, 2)]
                self.assertEqual(x[query + 1 : manual], [g[0] for g in goal])
                lex = [[-1, -1] for _ in OPS]
                for j in range(manual + 8, x.index(BIND), 3):
                    lex[x[j] - OP] = x[j + 1 : j + 3]
                expected = [token for v, _ in goal for token in [v, *lex[v - OP]]]
                self.assertEqual(x[x.index(BIND) + 1 : program], expected)
                result = parse(
                    x[program:], lex, x[manual + 2 : manual + 8], x[manual + 1]
                )
                self.assertEqual(result, goal)

    def test_vm(self):
        values = [1, 2, 3]
        expected = [
            [3, 4, 5],
            [2, 4, 6],
            [-1, 0, 1],
            [3, 1, 2],
            [1, 2],
            [3],
            values * 2,
            [1, 2, 3, 2],
            [2, 1, 2, 3],
            [1, 0, 1],
            [1, 2, 2],
            [2, 2, 3],
            [1, 3],
            [1],
            [3],
            [1],
        ]
        self.assertEqual([step(values, op, 2) for op in OPS], expected)
        self.assertEqual(step([], "rotate", 1), [])
        self.assertEqual(execute([[OP, NUM], [OP + 1, NUM + 2]], values), [6, 9, 12])

    def test_order_and_invalid_programs(self):
        form = [A, K, MARK, B, MARK + 1, MARK + 2]
        lex = [[48, 80], [49, 81]]
        body = [
            CODE,
            48,
            NUM,
            MARK,
            80,
            MARK + 1,
            MARK + 2,
            49,
            NUM + 1,
            MARK,
            81,
            MARK + 1,
            MARK + 2,
            END,
        ]
        goal = [[OP, NUM], [OP + 1, NUM + 1]]
        self.assertEqual(check(body, goal, lex, form, FWD, [[1]]), (True, True, True))
        self.assertEqual(check(body, goal, lex, form, REV, [[1]]), (True, False, False))
        for bad in [
            [],
            body[:-1],
            [CODE, END],
            [CODE, 50] + body[2:],
            body[:3] + [48] + body[4:],
        ]:
            self.assertRaises(ValueError, parse, bad, lex, form, FWD)

    def test_lookup_and_controls(self):
        tasks, lex, form, d = sample_worlds(13, 3, 2, "novel")
        q = np.array(
            [[FIND, OP, OP + 1, DOC], [FIND, OP, MARK, DOC], [DOC, OP, OP, FIND]]
        )
        manual, ok = lookup(q, lex, form, d, np.random.default_rng(54), False)
        self.assertEqual(ok.tolist(), [True, False, False])
        self.assertEqual(sorted(manual[0, 7::3]), [OP, OP + 1])
        self.assertTrue((manual[1:] == BLANK).all())
        for mode in ("blank", "wrong_manual", "paired", "moved_delimiter"):
            other = sample_worlds(13, 3, 2, mode)
            self.assertTrue(np.array_equal(tasks, other[0]))
            if mode == "paired":
                self.assertTrue(np.all(d != other[3]))
                self.assertTrue((lex[:, :, 0] != other[1][:, :, 0]).all())
            if mode == "moved_delimiter":
                self.assertTrue(np.all(other[2][:, -1] == K))


if __name__ == "__main__":
    unittest.main()
