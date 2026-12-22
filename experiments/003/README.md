# Experiment 003 · Can a small model write a rule once and reuse it?

[Lab notebook](../README.md) · [Original plan](PLAN.md) · [Run it locally](METHOD.md) · [A in detail](REPEAT.md) · [A data](repeat/summary.json) · [B and C data](skills/summary.json)

**A saved procedure translated 100-step programs without another model call.** It worked on 512 of 768 attempts at that length. All 256 misses came from the same missing procedure. The network had written it incorrectly and the verifier refused to save it.

The distinction matters. The model reads one syntax line and produces a small sequence of instructions. An external loop applies them to as many operations as the task contains. That loop accounts for the scaling to 100 steps. Learning to choose a correct sequence for unfamiliar rules is where the network still struggles.

<p align="center">
  <img src="../../docs/assets/transfer-003.svg" width="100%" alt="Out of 768, reserved nesting rose from 652 to 728 to 768. Five-slot flat fell from 691 to 514 to 0. No punctuation fell from 223 to 155 to 0.">
</p>

## A · Repeating layers helped some layouts

I trained the direct writer again with the same examples as 002 and ran the middle three layers twice. On the reserved nested layouts it improved from **84.9% to 94.8%**. On the shortest nested rule it fell from 29.0% to 20.2%. A third pass at inference reached 733/768 on the reserved family but lost another 25 on the shortest rule.

Both direct models got **0/256** on the five-operation test. I checked the queries and every single one was malformed, so the host returned a blank manual. [See a failure, the per-length results and the pass-count comparison](REPEAT.md).

## B · Generating a reusable procedure

The [first reserved test](skills/nested_new.jsonl#L1) asks for `repeat 3 above 6`. The glossary maps `repeat` to `lo al` and `above` to `ko ax`. Only the syntax line goes into the model.

```text
Rule         nest @ $n $inner $head $tail
Prediction   input left $n left @ right $head right $tail end

Start        input
repeat 3     @ 3 input lo al
above 6      @ 6 @ 3 input lo al ko ax
```

The procedure starts with the word `input`. For each operation it puts the number on the left, then places `@` to the left of that. The two syllables go on the right. The procedure contains no command spellings, numbers or limit on the goal length.

| Test | Distinct syntax lines shown to B | B exact out of 768 |
| --- | ---: | ---: |
| [Novel flat](skills/novel.jsonl) | 762 | 768 |
| [Final argument](skills/moved_delimiter.jsonl) | 762 | 768 |
| [Five slots, flat](skills/flat_five.jsonl) | 756 | 0 |
| [Familiar nesting](skills/nested_seen.jsonl) | 748 | 768 |
| [Reserved nesting](skills/nested_new.jsonl) | 635 | 768 |
| [Alternate nested rule](skills/alternate.jsonl) | 635 | 768 |
| [Hidden slots](skills/no_rule.jsonl) | 3 | 0 |
| [Incorrect rule](skills/wrong_rule.jsonl) | 635 | 0 |
| [No punctuation](skills/bare.jsonl) | 1 | 0 |

The teacher supplies worked rule-to-procedure examples during training. The executor supplies the loop, dictionary lookup and insertion operations. A straightforward handwritten compiler could solve this small formal grammar. The result shows the model learned a useful part of that translation from demonstrations. It leaves independent algorithm discovery and ordinary prose documentation untested.

### One missing symbol

Removing `@` from that first example gives the [punctuation-free test](skills/bare.jsonl#L1). The predicted procedure now emits both syllables twice.

```text
Rule         nest $n $inner $head $tail
Prediction   input left $n right $head right $head right $tail right $tail end
Expected     6 3 input lo al ko ax
Actual       6 3 input lo lo al al ko ko ax ax
```

That one rule accounts for 768 short failures. The new flat width also failed across 756 distinct manuals. In 429 of the 768 flat attempts the model never emitted the stop token within its budget.

**Extra check after the planned runs.** I kept the checkpoint frozen and tried all 24 orders of the four nested fields on a fixed three-operation task. All 24 failed. I then inserted one symbol at every possible position, using each of 16 symbols. All 1,920 passed, including the 160 with a reserved field order. Both width and punctuation changed, so this check cannot isolate which mattered. [Diagnostic code](../../diagnose_width.py) · [Every attempt](skills/width_check.jsonl)

## C · Saving only procedures that passed

The frozen B model generated 500 distinct candidates from the four-step tests. A separate parser checked each candidate on one-operation and three-operation probes. **499 passed.** The rejected procedure was the [duplicated syllable case](skills/admission.jsonl#L500). I wrote the accepted instructions to a [35,294-byte JSON file](skills/skills.json), loaded it again and rechecked each entry. The file holds only the rules and instructions. It excludes the model, glossaries, parser and runtime.

The next set used new goals and spellings. For every length, the two paths attempted 256 tasks per family. A cache miss counted as a failure. No retries or model calls were allowed on the reuse path.

| Operations | Fresh B, exact | Saved C, exact | Saved flat | Saved reserved nesting | Saved without punctuation |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 512/768 | 512/768 | 256/256 | 256/256 | 0/256 |
| 16 | 512/768 | 512/768 | 256/256 | 256/256 | 0/256 |
| 32 | 512/768 | 512/768 | 256/256 | 256/256 | 0/256 |
| 100 | 512/768 | 512/768 | 256/256 | 256/256 | 0/256 |
| **Total** | **2,048/3,072** | **2,048/3,072** | **1,024/1,024** | **1,024/1,024** | **0/1,024** |

All 2,048 hits were exact. The other 1,024 requests were misses caused by the single rejected rule. Across 468 distinct changed keys outside the candidate bank there were no accidental hits. The loader rejected a deliberately truncated entry.

| Trace | Fresh procedure | Disk reuse |
| --- | --- | --- |
| New flat rules | [B](skills/long_novel.jsonl) | [C](skills/reuse_novel.jsonl) |
| Reserved nesting | [B](skills/long_nested_new.jsonl) | [C](skills/reuse_nested_new.jsonl) |
| Punctuation-free | [B](skills/long_bare.jsonl) | [C](skills/reuse_bare.jsonl) |

### What reuse cost

Building the bank took 247.2 ms for batched GPU generation, 8.1 ms to verify and write, then 12.8 ms to load and recheck. For a fair timing comparison I counted only the two families where both paths produced every program. Across those 2,048 tasks the fresh path took **626.2 ms** to generate procedures and emit programs. Warm lookup and emission took **28.1 ms**. These measurements exclude scoring and one-time setup. They describe batched processing on this machine. The full timing breakdown, including misses, is in [the summary](skills/summary.json).

## Run record

| Setting | 003A | 003B |
| --- | ---: | ---: |
| Trainable parameters | 20,102,400 | 20,102,400 |
| Block applications | 14 | 11 |
| Training examples | 1,843,200 | 1,843,200 |
| Nonpadding tokens | 110,455,680 | 39,558,144 |
| Training seconds | 378.47 | 97.11 |
| Peak GPU allocation | 6,318 MiB | 1,832 MiB |
| Training curves | [A](repeat/metrics.jsonl) | [B](skills/metrics.jsonl) |

Run on 2026-12-22 with one RTX 4090, PyTorch 2.9.1+cu128 and BF16. Both use seed 43117 and one initialization. A has extra computation. B has shorter targets and moves more work into the host. C uses the same B checkpoint. The [method](METHOD.md) covers the comparison limits, seeds, replay commands and evidence format. The summaries contain the checkpoint hashes.

The next question is whether the compiler can handle missing punctuation when rule width varies independently of the symbols. A useful control would hold the input width constant while changing whether a slot emits a literal or nothing.
