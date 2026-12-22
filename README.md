<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/manual-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/manual-light.svg">
  <img alt="ManualLab" src="docs/assets/manual-light.svg" width="340">
</picture>

**How much can a small model figure out if you give it the manual?**

![Parameters](https://img.shields.io/badge/parameters-20.1M-087F71)
![Training](https://img.shields.io/badge/training-from_scratch-3467A9)
![GPU](https://img.shields.io/badge/GPU-1%C3%97_RTX_4090-49677E)
[![Experiment](https://img.shields.io/badge/experiment-003-C47F36)](experiments/003/README.md)

<p>
  <a href="#the-idea">The idea</a> &middot;
  <a href="#one-real-program">Example</a> &middot;
  <a href="#how-i-test-it">Method</a> &middot;
  <a href="experiments/003/README.md">Latest results</a> &middot;
  <a href="#try-it">Quick start</a> &middot;
  <a href="experiments/README.md">Lab notebook</a>
</p>

</div>

## The idea

I wanted to see how much of a local AI's knowledge could live on disk. If the model learns how to find and use information, could I give it a new programming language just by changing the documentation?

I started with a 20 million parameter transformer, random weights and one RTX 4090. I generated small programming languages, trained the model to look up commands and write programs, then froze its weights and gave it manuals for dialects it had never seen.

## Experiment 003 · Can I save what the model figured out?

I gave a 20M model one syntax line and trained it to write a procedure I could save. Then I changed the command spellings and asked for programs up to 100 operations long.

**At 100 operations, 512 of 768 programs were exactly right without calling the model again.** The other 256 requests all needed the same rule. The model had duplicated both command syllables and the verifier refused to save that procedure.

<p align="center">
  <img src="docs/assets/transfer-003.svg" width="100%" alt="Reserved nesting improved from 652 to 728 to 768 out of 768. The procedure model missed every five-slot flat and punctuation-free nested task.">
</p>

- **003A** ran three middle layers twice. That helped reserved nesting, but made two unfamiliar instruction lengths harder.
- **003B** generated short procedures from the manual. The host looked up command spellings and ran the loop. All 768 reserved nested tests passed. All 768 punctuation-free tests failed.
- **003C** saved 499 verified procedures in 35,294 bytes. Across lengths 8, 16, 32 and 100, all 2,048 cache hits were exact and 1,024 requests missed.

The procedures came from supervised examples. The external loop handled the long programs. [See the actual instructions, failures and timings](experiments/003/README.md) or [reproduce the three tests](experiments/003/METHOD.md).

## Experiment 002 · Different syntax, same 20M model size

I changed the training examples so instructions could have different lengths and one expression could wrap around another. Then I held back a whole family of rules where the number goes before the inner expression and the command name comes after it.

**The model got 652 of 768 programs exactly right (84.9%).** I left the command glossary in place and hid just the syntax rule. It got zero.

| Same goals, one attempt each | Experiment 001 | Experiment 002 |
| --- | ---: | ---: |
| Unfamiliar six-slot layouts | 559/768 | **768/768** |
| Number in the final slot | 31/768 | **768/768** |
| Reserved nested layouts | Untested | **652/768** |
| Nesting without punctuation | Untested | **223/768** |

Here's what the new model wrote using [Coil](coil.txt). It's the same task as the Rill example below. Start at `input`, multiply by 3, add 2 and keep the first 3 numbers.

```text
3 ( 2 ( 3 ( input ) gi at ) la in ) mi eh
```

The biggest drop came when I removed punctuation and shortened the rule. On four-step programs with that grammar it got **0 of 256** right. [See what broke, the controls and all 6,912 attempts](experiments/002/README.md).

## Experiment 001 · Reading the manual

**It looked up all the right commands in 768 out of 768 trials. It wrote the exact program in 559.** The interesting part is what happened in between.

<p align="center">
  <img src="docs/assets/transfer.svg" width="100%" alt="Exact matches with new names alone 100%, new names and syntax 72.8%, a number in the final slot 4%, and no manual 0%.">
</p>

## One real program

I wrote a little language called [Rill](rill.txt). It runs the **last instruction first**. I asked the model to multiply each number by 3, add 2, then keep the first 3 numbers.

| Step | Actual text |
| --- | --- |
| Task | `multiply 3 add 2 take 3` |
| Model's lookup | `lookup multiply add take manual` |
| Manual's syntax rule | `backward $tail ( $head $n ) ;` |
| Entries returned | `add la in` · `multiply gi at` · `take mi eh` |
| Model's mapping | `bind multiply gi at add la in take mi eh` |

The model wrote the following program. The last line multiplies by 3, so it runs first.

```text
eh ( mi 3 ) ;
in ( la 2 ) ;
at ( gi 3 ) ;
```

The [independent Rill interpreter](rill_test.py) turned `[4, 2, 7, 1]` into **`[14, 8, 23]`**. Across the full Rill test the model got [247 of 384 programs](experiments/001/binding/rill.jsonl#L129) exactly right.

## How I test it

1. **Generate a language.** Randomize command spellings, punctuation, argument positions and execution direction. Reserve entire layouts and a quarter of all possible two-syllable command names for testing.
2. **Teach the process.** Train on demonstrations with generated manuals. The model learns to request entries and write code. In the second run it also writes down which spelling goes with each operation.
3. **Freeze the weights.** Present fresh tasks, shuffle the requested reference entries and give the model one attempt. No worked examples from the test language, hints about errors or retries.
4. **Run the code.** Check the instructions and their order, then execute the program on eight hidden lists. A wrong program can happen to pass all eight, so exact matches are the primary score.

In Experiment 001 I also hid the manual, supplied incorrect definitions, and changed both the language and the manual together. The model got **zero exact matches** with missing or incorrect documentation. It wrote two different correct programs for **461 pairs** when the language changed along with its manual.

This is how the direct models work. In 003B the model gets just the syntax line. A small executor applies the generated procedure to the requested steps and glossary. All the tasks supply the operations in order. Planning an algorithm, reading prose documentation and learning what a new operation does are still open questions.

[Experiment 001](RESULTS.md) · [Experiment 002](experiments/002/README.md) · [Experiment 003](experiments/003/README.md) · [Training protocol](EXPERIMENT.md) · [Raw evidence](experiments/README.md)

## Try it

**Check the published results without a GPU.** This reads the saved predictions and recounts the scores using only Python's standard library.

```sh
git clone https://github.com/basezero-projects/ManualLab.git
cd ManualLab
python verify_results.py experiments/001
python verify_results.py experiments/002
python verify_003.py experiments/003
```

**Train a fresh model for Experiment 003B and run B and C.** I tested this on Windows with Python 3.12, uv and a CUDA GPU with BF16 support. The repository includes training code and traces. Weights are generated locally.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe --index https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match -r requirements.txt
.venv\Scripts\python.exe -B train.py runs/compiler --experiment 003b
.venv\Scripts\python.exe -B evaluate_skills.py runs/compiler/final.pt runs/003/skills
```

See [the 003 run guide](experiments/003/METHOD.md) for A and the baseline, or [the manual format](EXPERIMENT.md) to write a dialect of your own.

## What I want to test next

Why did every four-field nested rule fail when adding a single symbol fixed all 1,920 variants? I want to separate the effect of punctuation from the length of the rule. A second question is whether the model can choose a different procedure for each operation in one program.

[Experiment log](experiments/README.md) · [Changes](CHANGELOG.md)
