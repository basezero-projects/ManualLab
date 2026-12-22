"""Offline recount of recorded evaluations using the Python standard library."""

import json
import sys
from pathlib import Path


def require(condition, context):
    if not condition:
        raise ValueError(f"Trace mismatch in {context}")


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def mapping_correct(row):
    entries = row["response"].split()[7:]
    glossary = {entries[i]: entries[i + 1 : i + 3] for i in range(0, len(entries), 3)}
    expected = ["bind"]
    for op in row["goal"].split()[::2]:
        if op not in glossary:
            return False
        expected.extend([op, *glossary[op]])
    return row["bindings"].split() == expected


def recount(folder):
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    require(read_rows(folder / "metrics.jsonl")[-1] == summary["training"], folder)
    keys = {(n, i) for n in (2, 3, 4) for i in range(summary["per_length"])}
    runs = {}
    for mode, stats in summary["results"].items():
        path = folder / f"{mode}.jsonl"
        data = read_rows(path)
        rows = {(r["n"], r["id"]): r for r in data}
        require(rows.keys() == keys and len(data) == len(keys) == stats["total"], path)
        for field in ("requested", "parsed", "passed", "exact"):
            require(sum(r[field] for r in data) == stats[field], (path, field))
        require(all(r["exact"] <= r["passed"] <= r["parsed"] for r in data), path)
        for n in (2, 3, 4):
            correct = sum(r["exact"] for r in data if r["n"] == n)
            print(
                f"{folder.name:8} {mode:18} {n} steps  {correct}/{summary['per_length']}"
            )
        print(f"{folder.name:8} {mode:18} exact    {stats['exact']}/{len(data)}")
        runs[mode] = rows
    novel = runs["novel"]
    for mode in ("paired", "blank", "wrong_manual", "moved_delimiter"):
        require(all(r["goal"] == runs[mode][k]["goal"] for k, r in novel.items()), mode)
    changed = sum(
        r["exact"]
        and runs["paired"][k]["exact"]
        and runs["paired"][k]["generated"] != r["generated"]
        for k, r in novel.items()
    )
    require(changed == summary["results"]["paired"]["both_exact_changed"], "paired")
    print(f"Both programs exact and different: {changed}/{len(keys)}")
    return summary, runs


def verify(root):
    pilot, first = recount(root / "pilot")
    binding, second = recount(root / "binding")
    require(pilot["seed"] == binding["seed"], "evaluation seed")
    for mode, rows in first.items():
        require(rows.keys() == second[mode].keys(), mode)
        for key, row in rows.items():
            for field in ("goal", "query", "response"):
                require(row[field] == second[mode][key][field], (mode, key, field))
    novel = second["novel"]
    count = sum(mapping_correct(r) for r in novel.values())
    print(f"Correct command mappings: {count}/{len(novel)}")
    rill = read_rows(root / "binding" / "rill.jsonl")
    require(all((r["goal"] == r["interpreted"]) == r["exact"] for r in rill), "Rill")
    hits = sum(r["exact"] for r in rill)
    print(f"Rill exact: {hits}/{len(rill)}")
    if root.name == "001":
        require(
            len(novel) == count == 768 and len(rill) == 384 and hits == 247,
            "001 counts",
        )
        require(pilot["results"]["novel"]["exact"] == 172, "pilot score")
        expected = {
            "novel": 559,
            "blank": 0,
            "wrong_manual": 0,
            "paired": 557,
            "moved_delimiter": 31,
            "familiar": 768,
            "syntax_only": 545,
            "spelling_only": 768,
            "repeated_verb": 538,
        }
        require(
            {k: v["exact"] for k, v in binding["results"].items()} == expected,
            "001 scores",
        )
    print("Saved results verified.")


def reference(row):
    # Build the expected text directly, independently of the training array
    # operations and the parser that originally scored each prediction.
    n = row["n"]
    mode, *slots = row["rule"].split()
    entries = row["manual"].split()[-3 * n :]
    lex = {entries[i]: entries[i + 1 : i + 3] for i in range(0, len(entries), 3)}
    goal = row["goal"].split()
    body = ["input"] if mode == "nest" else []
    mapping = ["bind"]
    for name, arg in zip(goal[::2], goal[1::2], strict=True):
        head, tail = lex[name]
        mapping.extend([name, head, tail])
        substitutions = {"$head": [head], "$tail": [tail], "$n": [arg], "$inner": body}
        line = [x for slot in slots for x in substitutions.get(slot, [slot])]
        if mode == "nest":
            body = line
        elif mode == "backward":
            body = line + body
        else:
            body.extend(line)
    return " ".join(["write", *body, "end"]), " ".join(mapping)


def verify_syntax(root):
    summary = json.loads((root / "summary.json").read_text(encoding="utf8"))
    require(
        set(summary["results"])
        == {
            "novel",
            "moved_delimiter",
            "flat_five",
            "nested_seen",
            "nested_new",
            "alternate",
            "no_rule",
            "wrong_rule",
            "bare",
        },
        "complete syntax suite",
    )
    require(summary["meta"]["params"] == 20102400, "model size")
    require(read_rows(root / "metrics.jsonl")[-1] == summary["training"], "training")
    expected_keys = {(n, i) for n in (2, 3, 4) for i in range(summary["per_length"])}
    records = {}
    for mode, stats in summary["results"].items():
        data = read_rows(root / f"{mode}.jsonl")
        rows = {(r["n"], r["id"]): r for r in data}
        require(
            rows.keys() == expected_keys and len(data) == len(rows) == stats["total"],
            mode,
        )
        for key, r in rows.items():
            if mode not in ("wrong_rule", "no_rule"):
                require(r["manual"].startswith(r["rule"] + " "), (mode, key, "rule"))
            code, mapping = reference(r)
            require((r["code"] == code) == r["exact"], (mode, key, "program"))
            require((r["mapping"] == mapping) == r["mapped"], (mode, key, "mapping"))
            require(r["exact"] <= r["passed"] <= r["parsed"], (mode, key, "execution"))
        for field in ("mapped", "parsed", "passed", "exact"):
            require(sum(r[field] for r in data) == stats[field], (mode, field))
        counts = [sum(r["exact"] for r in data if r["n"] == n) for n in (2, 3, 4)]
        require(counts == stats["by_length"], mode)
        records[mode] = rows
        print(f"{mode:17} {stats['exact']}/{len(data)}   by length {counts}")
    for mode in ("novel", "moved_delimiter"):
        old = read_rows(root.parent / "001" / "binding" / f"{mode}.jsonl")
        require(len(old) == len(expected_keys), mode)
        for r in old:
            new = records[mode][r["n"], r["id"]]
            require(
                (r["goal"], r["query"], r["response"])
                == (new["goal"], new["query"], new["manual"]),
                mode,
            )
    both = 0
    for key, row in records["nested_new"].items():
        alt, hidden, wrong = [
            records[m][key] for m in ("alternate", "no_rule", "wrong_rule")
        ]
        require(
            alt["manual"] == wrong["manual"]
            and row["rule"] == hidden["rule"] == wrong["rule"],
            key,
        )
        require(row["rule"] != alt["rule"], key)
        require(
            hidden["manual"].split()[1 : -3 * key[0]]
            == ["?"] * (len(row["rule"].split()) - 1),
            key,
        )
        for r in (row, alt):
            rule = r["rule"].split()
            require(
                rule.index("$n")
                < rule.index("$inner")
                < min(rule.index("$head"), rule.index("$tail")),
                key,
            )
        for group in records.values():
            other = group[key]
            require(
                other["goal"] == row["goal"]
                and other["manual"].split()[-3 * key[0] :]
                == row["manual"].split()[-3 * key[0] :],
                key,
            )
        both += row["exact"] and alt["exact"] and row["code"] != alt["code"]
    print(f"Two correct, distinct nested programs: {both}/{len(expected_keys)}")
    print("Saved syntax results verified.")


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if path.name == "002":
        verify_syntax(path)
    else:
        verify(path)
