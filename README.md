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
[![Experiment](https://img.shields.io/badge/experiment-001-C47F36)](RESULTS.md)

<p>
  <a href="#the-idea">The idea</a> &middot;
  <a href="#one-real-program">Example</a> &middot;
  <a href="#how-i-test-it">Method</a> &middot;
  <a href="RESULTS.md">Results</a> &middot;
  <a href="#try-it">Quick start</a> &middot;
  <a href="experiments/README.md">Lab notebook</a>
</p>

</div>

## The idea

I wanted to see how much of a local AI's knowledge could live on disk. If the model learns how to find and use information, could I give it a new programming language just by changing the documentation?

I started with a 20 million parameter transformer, random weights and one RTX 4090. I generated small programming languages, trained the model to look up commands and write programs, then froze its weights and gave it manuals for dialects it had never seen.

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

1. **Generate a language.** Randomize command spellings, punctuation, argument positions and execution direction. Reserve 15 of the 60 syntax patterns and a quarter of all possible two-syllable command names for testing.
2. **Teach the process.** Train on demonstrations with generated manuals. The model learns to request entries and write code. In the second run it also writes down which spelling goes with each operation.
3. **Freeze the weights.** Present fresh tasks, shuffle the requested reference entries and give the model one attempt. No worked examples from the test language, hints about errors or retries.
4. **Run the code.** Check the instructions and their order, then execute the program on eight hidden lists. A wrong program can happen to pass all eight, so exact matches are the primary score.

For the same 768 tasks I also hid the manual, supplied incorrect definitions, and changed both the language and the manual together. The model got **zero exact matches** with missing or incorrect documentation. It wrote two different correct programs for **461 pairs** when the language changed along with its manual.

The biggest limitation so far is structure. Moving a number into a slot that always held punctuation during training dropped exact matches to **31 of 768**. The model already knows the 16 operations and gets the requested steps in order. Figuring out the algorithm, reading prose documentation and learning what a new operation does are still open questions.

[Full results and failed examples](RESULTS.md) · [Training protocol](EXPERIMENT.md) · [Run history and raw evidence](experiments/README.md)

## Try it

**Check the published results without a GPU.** This reads the saved predictions and recounts the scores using only Python's standard library.

```sh
git clone https://github.com/basezero-projects/ManualLab.git
cd ManualLab
python verify_results.py experiments/001
```

**Train a fresh model.** I tested this on Windows with Python 3.12, uv and a CUDA GPU with BF16 support. The second run took 5 minutes 16 seconds and peaked at 5,065 MiB of PyTorch allocations. Setup and evaluation time are separate. The repository includes the training code and traces. Weights are generated locally.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe --index https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match -r requirements.txt
.venv\Scripts\python.exe -B train.py runs/local
.venv\Scripts\python.exe -B play.py runs/local/final.pt rill.txt "multiply 3 add 2 take 3"
```

See [the experiment guide](EXPERIMENT.md) to run the full evaluation or write a manual of your own.

## What I want to test next

Can the model follow a rule that conflicts with a pattern it saw throughout training? The next test I'd run would vary instruction lengths and move the argument through every position, then reserve entire layouts for evaluation. I'd keep the command names and tasks fixed so it's clear what changed.

[Experiment log](experiments/README.md) · [Changes](CHANGELOG.md)
