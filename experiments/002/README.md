# Experiment 002 · Can a manual teach a new syntax?

[Notebook](../README.md) · [Test plan](PLAN.md) · [Training guide](../../EXPERIMENT.md) · [Recorded totals](summary.json) · [Training metrics](metrics.jsonl)

**652 out of 768 programs were exactly right (84.9%)** on a family of nested expressions excluded from training. Hiding just the syntax rule dropped that to zero, even with the command definitions available.

The clearest improvement came on an old failure. In [Experiment 001](../../RESULTS.md), moving the number to the end of an instruction broke almost every program. This time the model got all 768 of those same programs right.

## What changed

I kept the same transformer, started from random weights and changed the languages used for training. The first experiment repeated six tokens per instruction. This model saw several instruction lengths and learned to wrap one operation around another.

I excluded **every** nested pattern in which the number comes before the inner expression and both command syllables follow it. That's 110 possible layouts across widths 5, 6 and 7, ignoring punctuation choices. The primary sample covered 107 of them. All nine tests use the same goals and command glossary for a given case. The model receives a structured manual after it requests the commands. No target-language demonstrations, execution feedback or repairs are available at test time.

### Same task, different grammar

The [Coil manual](../../coil.txt) and [Rill manual](../../rill.txt) share a vocabulary. For `multiply 3 add 2 take 3`, the original Rill program ran three instructions from last to first. Coil uses a single expression that runs from the inside out.

```text
Rill   eh ( mi 3 ) ; in ( la 2 ) ; at ( gi 3 ) ;
Coil   3 ( 2 ( 3 ( input ) gi at ) la in ) mi eh
```

The Coil rule is `$n ( $inner ) $head $tail`. The innermost expression multiplies by three. The next adds two. The last keeps three items. In a separate live replay the frozen model produced the Coil program above and the interpreter returned `[14, 8, 23]` from `[4, 2, 7, 1]`. This illustration is outside the scored sample.

## Results

Each row contains 768 attempts. Exact means the parsed operations, arguments and execution order match the requested steps. Passing all eight hidden lists is less strict. The length columns show exact programs out of 256 for each length. Each test name links to the raw predictions.

| Test | 2 steps | 3 steps | 4 steps | Exact | Passed 8 inputs |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Original unfamiliar flat layouts](novel.jsonl) | 256 | 256 | 256 | 768 (100%) | 768 |
| [Original final-slot test](moved_delimiter.jsonl) | 256 | 256 | 256 | 768 (100%) | 768 |
| [Unseen flat width 5](flat_five.jsonl) | 254 | 255 | 182 | 691 (90.0%) | 692 |
| [Familiar nested layouts](nested_seen.jsonl) | 256 | 256 | 256 | 768 (100%) | 768 |
| **[Reserved nested family](nested_new.jsonl)** | **255** | **223** | **174** | **652 (84.9%)** | **658** |
| [Second reserved rule](alternate.jsonl) | 255 | 223 | 183 | 661 (86.1%) | 667 |
| [Rule hidden](no_rule.jsonl) | 0 | 0 | 0 | 0 | 0 |
| [Wrong rule](wrong_rule.jsonl) | 0 | 0 | 0 | 0 | 0 |
| [Punctuation-free width 4](bare.jsonl) | 216 | 7 | 0 | 223 (29.0%) | 223 |

**Changing only the rule.** The alternate test keeps the goal, glossary and width fixed while changing the layout and punctuation. For 591 of 768 pairs (77.0%) the model produced different, exactly correct programs for both manuals. The wrong-rule control shows the alternate manual but scores against the original interpreter. All 768 outputs matched those generated for the alternate manual. None parsed under the original rule. The hidden-rule control keeps the word `nest`, the slot count and the shuffled glossary.

**Revisiting the baseline.** On the same goals and manuals, the original unfamiliar flat test rose from 559 to 768 exact and the final-slot test rose from 31 to 768. The earlier model always saw punctuation in the final slot. The new one saw numbers there in other layouts. Both original sets of 15 six-slot layouts were still excluded. The result shows that varied training helped on these examples. It cannot identify which training change mattered most.

### Where it broke

The model mapped all 768 glossaries correctly on the primary test. Of its 116 misses, 91 failed to parse and 25 parsed as a different program. Six of those wrong programs happened to pass all eight inputs.

[Case 4 with three operations](nested_new.jsonl#L261) asked for `count 4 append 3 take 2`. The model got the numbers in the correct order but inserted a lookup command where the input belonged.

```text
Rule       $n $inner $tail $head |
Expected   2 3 4 input ig re | is le | in ra |
Generated  2 3 4 lookup count re | is le | ig re |
```

Length mattered. Exact matches on the reserved family fell from 255/256 for two operations to 174/256 for four. On the punctuation-free rule, the shortest nesting rule in this experiment, the model got **zero of 256** four-operation programs right. That test changes length and punctuation together, so it cannot tell which caused the drop.

## Run record

| Setting | Value |
| --- | --- |
| Training | One random initialization, 20,102,400 parameters, 11 blocks, 80 tokens of context |
| Budget | 4,800 steps × 384 examples, 110,455,680 nonpadding tokens |
| Hardware | One RTX 4090, BF16, PyTorch 2.9.1+cu128 |
| Training time | 300.52 seconds, peak PyTorch allocation 5,065 MiB |
| Seeds | Training 43117, evaluation 151102581899190 |
| Comparison | Same architecture, initialization seed, optimizer and example count as the Experiment 001 mapping run. Different training data and token count |
| Code | [Generator](../../syntax.py) · [Scoring](../../evaluate_syntax.py) · [Interpreter](../../machine.py) |
| Evidence | [Checkpoint digest and totals](summary.json) · [Training curve data](metrics.jsonl) |

Run `python verify_results.py experiments/002` from the repository root. This rebuilds expected source text independently from the saved rules, goals and glossaries, checks the scores and compares the original cases across experiments. It recounts the saved execution verdicts without rerunning inference. Follow [the reproduction guide](../../EXPERIMENT.md) to train fresh weights.

This is one training run on short synthetic programs. The model learned to use an unfamiliar arrangement of familiar syntax elements. It already knew the operations, the notation used in the manual and the idea of nesting. A language with unfamiliar semantics, free-form documentation or an unspecified algorithm remains untested.
