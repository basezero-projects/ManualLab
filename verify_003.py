"""Recount 003 and independently replay every predicted procedure without PyTorch."""

import json
import sys
from itertools import permutations
from pathlib import Path

from verify_results import read_rows, reference, require

SHORT = (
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
LONG = ("novel", "nested_new", "bare")
EXTRA = (
    "pass1_nested_new",
    "pass1_bare",
    "pass3_nested_new",
    "pass3_bare",
    "baseline_five",
    "recurrent_five",
)


def replay(program, goal, lex):
    tokens = program.split()
    if (
        not 4 <= len(tokens) <= 16
        or len(tokens) % 2
        or tokens[0] not in ("input", "empty")
        or tokens[-1] != "end"
    ):
        return ""
    body = ["input"] if tokens[0] == "input" else []
    for name, arg in zip(goal[::2], goal[1::2], strict=True):
        h, t = lex[name].split()
        fields = {"$head": h, "$tail": t, "$n": arg}
        for side, field in zip(tokens[1:-1:2], tokens[2:-1:2], strict=True):
            if field not in fields and field not in tuple("()[]{}|:;,+!%=~@"):
                return ""
            if side not in ("left", "right"):
                return ""
            body.insert(0 if side == "left" else len(body), fields.get(field, field))
    return " ".join(["write", *body, "end"])


def expected(row, lex):
    verbs = row["goal"].split()[::2]
    manual = " ".join(v + " " + lex[v] for v in verbs)
    return reference({**row, "manual": manual})


def glossary(row):
    tokens = row["manual"].split()[-3 * row["n"] :]
    return {
        tokens[i]: " ".join(tokens[i + 1 : i + 3]) for i in range(0, len(tokens), 3)
    }


def counts(folder, summary, mode, lengths):
    rows = read_rows(folder / (mode + ".jsonl"))
    stats = summary["results"][mode]
    require(
        [(r["n"], r["id"]) for r in rows]
        == [(n, i) for n in lengths for i in range(256)],
        mode,
    )
    require(len(rows) == stats["total"], mode)
    require(all(r["exact"] <= r["passed"] <= r["parsed"] for r in rows), mode)
    for field in ("parsed", "passed", "exact", "mapped", "hit"):
        if field in rows[0]:
            require(sum(r[field] for r in rows) == stats[field], (mode, field))
    hits = [sum(r["exact"] for r in rows if r["n"] == n) for n in lengths]
    require(hits == stats["by_length"], mode)
    print(folder.name, mode, hits)
    return rows


def decoded(saved):
    names = {
        2: "left",
        12: "right",
        11: "empty",
        15: "input",
        7: "end",
        8: "$head",
        9: "$tail",
        10: "$n",
    }
    names.update(enumerate("()[]{}|:;,+!%=~@", 112))
    return " ".join(names[t] for t in saved)


def verify_cache(folder, summary, rules):
    data = read_rows(folder / "admission.jsonl")
    path = folder / "skills.json"
    saved = json.loads(path.read_text(encoding="utf8"))
    stats = summary["cache"]
    require(
        {r["rule"] for r in data} == rules
        and len(data) == len(rules) == stats["candidates"],
        "candidates",
    )
    require(
        len(saved) == stats["accepted"] and len(path.read_bytes()) == stats["bytes"],
        "cache",
    )
    require(set(saved) <= rules, "extra key")
    changed = set()
    for rule in rules:
        slots = rule.split()
        slots[-2:] = slots[-2:][::-1]
        changed.add(" ".join(slots))
    require(len(changed - rules) == stats["changed_key_misses"], "changed keys")
    lex = {"a": "ba ah", "b": "be ag", "c": "bi af"}
    for row in data:
        rule = row["rule"]
        ok = True
        for goal in ("a 1", "c 4 a 7 b 2"):
            test = {"n": len(goal.split()) // 2, "goal": goal, "rule": rule}
            ok &= replay(row["procedure"], goal.split(), lex) == expected(test, lex)[0]
        require(ok == row["accepted"] == (rule in saved), rule)
        if ok:
            require(decoded(saved[rule]) == row["procedure"], rule)
    print("Verified procedures", len(saved), "of", len(data))
    return {k: decoded(v) for k, v in saved.items()}


def verify_width(folder):
    goal = "a 3 b 2 c 5"
    lex = {"a": "ba af", "b": "be ag", "c": "bi ah"}
    remaining = set()
    for perm in permutations(("$head", "$tail", "$n", "$inner")):
        remaining.add("nest " + " ".join(perm))
        for pos in range(5):
            for literal in "()[]{}|:;,+!%=~@":
                remaining.add("nest " + " ".join((*perm[:pos], literal, *perm[pos:])))
    scores = {4: 0, 5: 0}
    for r in read_rows(folder / "width_check.jsonl"):
        rule = r["rule"]
        remaining.remove(rule)
        form = rule.split()[1:]
        require(
            r["reserved_order"]
            == (
                form.index("$n")
                < form.index("$inner")
                < min(form.index("$head"), form.index("$tail"))
            ),
            rule,
        )
        require(replay(r["procedure"], goal.split(), lex) == r["code"], rule)
        gold = expected({"n": 3, "goal": goal, "rule": rule}, lex)[0]
        require((r["code"] == gold) == r["exact"], rule)
        scores[len(form)] += r["exact"]
    require(not remaining, "missing width check")
    print("Width check", scores)


def verify(root):
    a, b = root / "repeat", root / "skills"
    base = root.parent / "002"
    sa, sb = [
        json.loads((d / "summary.json").read_text(encoding="utf8")) for d in (a, b)
    ]
    old = json.loads((base / "summary.json").read_text(encoding="utf8"))
    require(sa["baseline_sha256"] == old["sha256"], "baseline")
    require(sa["training"]["tokens"] == old["training"]["tokens"], "training stream")
    for d, s, kind, passes in ((a, sa, "003a", 2), (b, sb, "003b", 1)):
        m = s["meta"]
        require(s["per_length"] == 256 and s["seed"] == old["seed"], d)
        require(m["experiment"] == kind and m["passes"] == passes, d)
        require(
            (m["seed"], m["steps"], m["batch"], m["params"])
            == (43117, 4800, 384, 20102400),
            d,
        )
        require(
            read_rows(d / "metrics.jsonl")[-1] == s["training"]
            and s["training"]["step"] == 4800,
            d,
        )
    require(set(sa["results"]) == set(SHORT + EXTRA), "repeat suite")
    require(
        set(sb["results"])
        == set(SHORT) | {p + m for m in LONG for p in ("long_", "reuse_")},
        "skill suite",
    )
    five = []
    for mode in SHORT + EXTRA:
        longer = mode.endswith("_five") and mode != "flat_five"
        rows = counts(a, sa, mode, (5,) if longer else (2, 3, 4))
        if longer:
            tasks = [(r["goal"], r["glossary"], r["rule"]) for r in rows]
            if five:
                require(tasks == five, "five matched")
            five = tasks
            source = rows
        else:
            source = read_rows(
                base / (mode.removeprefix("pass1_").removeprefix("pass3_") + ".jsonl")
            )
        for r, ref in zip(rows, source, strict=True):
            key = (mode, r["n"], r["id"])
            require((r["goal"], r["rule"]) == (ref["goal"], ref["rule"]), key)
            if not longer:
                require((r["query"], r["manual"]) == (ref["query"], ref["manual"]), key)
            else:
                require(r["manual"].split() == ["?"] * 20, key)
            gold, mapping = expected(r, ref["glossary"] if longer else glossary(ref))
            require(
                (r["code"] == gold) == r["exact"]
                and (r["mapping"] == mapping) == r["mapped"],
                key,
            )
    rules = {}
    for mode in SHORT:
        source = read_rows(base / (mode + ".jsonl"))
        rows = counts(b, sb, mode, (2, 3, 4))
        for r, ref in zip(rows, source, strict=True):
            key = (mode, r["n"], r["id"])
            require(
                (r["goal"], r["rule"], r["glossary"])
                == (ref["goal"], ref["rule"], glossary(ref)),
                key,
            )
            require(r["shown"] == " ".join(ref["manual"].split()[: -3 * r["n"]]), key)
            require(
                replay(r["procedure"], r["goal"].split(), r["glossary"]) == r["code"],
                key,
            )
            require((r["code"] == reference(ref)[0]) == r["exact"], key)
            if mode in LONG and r["n"] == 4:
                rules[mode, r["id"]] = r["rule"]
    bank = verify_cache(b, sb, set(rules.values()))
    matched = {}
    for mode in LONG:
        raw, warm = [
            counts(b, sb, p + mode, (8, 16, 32, 100)) for p in ("long_", "reuse_")
        ]
        for r, w in zip(raw, warm, strict=True):
            key = r["n"], r["id"]
            goal = r["goal"].split()
            require(
                len(goal) == 2 * r["n"]
                and (r["goal"], r["glossary"])
                == matched.setdefault(key, (r["goal"], r["glossary"])),
                key,
            )
            require(r["shown"] == r["rule"] == rules[mode, r["id"]], key)
            gold = expected(r, r["glossary"])[0]
            require(w["hit"] == (r["rule"] in bank), key)
            for trace, p in ((r, r["procedure"]), (w, bank.get(r["rule"], ""))):
                require(trace["code"] == replay(p, goal, r["glossary"]), key)
                require((trace["code"] == gold) == trace["exact"], key)
    verify_width(b)
    print("Experiment 003 verified.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
