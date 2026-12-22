# Training and testing ManualLab

[Experiment 001 evidence](RESULTS.md) · [Experiment 002 plan](experiments/002/PLAN.md) · [Experiment 003 protocol](experiments/003/METHOD.md) · [All experiments](experiments/README.md)

This experiment tests whether a small transformer can use a compact reference manual to write a program in an unfamiliar dialect. It runs locally on a CUDA GPU. The language manipulates a list of integers. The task supplies an ordered sequence of two to four operations. Designing the algorithm from a high-level request is outside this test.

## Run locally

For an offline recount with standard Python, see [the notebook](experiments/README.md). For training, open PowerShell in the cloned repository on a Windows PC with a BF16-capable CUDA GPU. Use Python 3.12 and uv. PyTorch runs the model and NumPy generates the tasks. The pinned requirements include their dependencies.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe --index https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match -r requirements.txt
.venv\Scripts\python.exe -B -m unittest -v
.venv\Scripts\python.exe -B train.py runs/local
.venv\Scripts\python.exe -B play.py runs/local/final.pt rill.txt "multiply 3 add 2 take 3" --values 4 2 7 1
```

These commands reproduce the Experiment 001 mapping run. If you already have an environment, skip setup. The last command prints the query, manual excerpt, generated mapping, program and executed result. Checkpoints stay local. The first experiment's direct pilot is preserved as recorded evidence only.

## Experiment 003

The [reproduction guide](experiments/003/METHOD.md) covers recurrent generation, compiling a manual into a procedure and testing a verified disk cache. All use the same environment as 002. Start with `python -B verify_003.py experiments/003` for an offline recount including the 100-operation cases.

## Experiment 002

Use fresh destinations. The transformer has exactly the same 20,102,400 parameters. The training demonstrations change and three reserved tokens now stand for `nest`, `$inner` and `input`.

```powershell
.venv\Scripts\python.exe -B train.py runs/syntax --experiment 002
.venv\Scripts\python.exe -B evaluate_syntax.py runs/syntax/final.pt runs/syntax-eval
.venv\Scripts\python.exe -B play.py runs/syntax/final.pt coil.txt "multiply 3 add 2 take 3"
python verify_results.py experiments/002
```

The last command checks the published records. Your predictions are in `runs/syntax-eval`. Defaults use the original evaluation seed and 256 cases per length. Use `--seed` and a separate destination for new samples.

### Nested expressions

The [Coil manual](coil.txt) uses Rill's 16 spellings with a different grammar. Its rule is `nest $n ( $inner ) $head $tail`. Start with the literal `input`. Each step replaces the current expression with one that wraps it. The inner expression runs first. For example, the reference translation of multiply by 3, add 2 and take 3 is

```text
3 ( 2 ( 3 ( input ) gi at ) la in ) mi eh
```

The manual can put the inner expression at any slot in a nested rule. A flat rule repeats in forward or backward order and has no inner expression. Use 4 to 7 slots, counting punctuation. The model gets the lookup window and a fixed mapping window. It must decide when to emit `end` within a common output budget for that task length. The evaluator ignores tokens after that marker.

### What stayed out of training

Each batch draws flat or nested syntax with equal probability and then draws one allowed width uniformly. Flat widths are 4, 6 and 7. Nested widths are 5, 6 and 7. The templates, spellings, goals and punctuation vary per example within a batch.

- Among six-slot flat layouts, the 15 original novel layouts and their 15 final-slot variants are excluded. The argument can end an instruction elsewhere in training.
- Among nested layouts, all 110 patterns where the argument comes before the inner expression and both syllables follow it are excluded. This counts 10 five-slot, 30 six-slot and 70 seven-slot patterns before punctuation choices.
- Flat width 5 and nested width 4 are absent from training. They test whether a familiar rule can be applied at a different length.
- The held-out syllable pairs remain the same. The code never trains on the evaluation programs or the Coil manual.

See [the frozen test plan](experiments/002/PLAN.md) and [the implementation](evaluate_syntax.py) for controls. The protocol below describes the original six-slot experiment.

## How to read an Experiment 001 manual

The first line of `rill.txt` specifies execution direction and a six-token instruction pattern. Each row below it assigns two syllables to an operation. The interpreter substitutes the first syllable for `$head`, the second for `$tail`, and an integer from 1 to 8 for `$n`. It reads the other symbols literally. In a backward language the last instruction executes first.

To make a custom dialect, copy the manual, swap spellings between rows, change direction or move slots. Use exactly three distinct punctuation tokens, one head, one tail and one argument per instruction. Keep spaces between all tokens. The head vocabulary is the product of `bdgklmpr` and `aeio`. Tails use `aeio` followed by `fghlnstx`. Punctuation options are defined in `world.py`. Each of the 16 operations must have a distinct spelling. The program reader accepts out-of-distribution patterns, which may lead to failures. The independent Rill test applies only to the original manual.

| Operation | Effect for argument k |
|---|---|
| add, multiply, subtract, mod | Apply arithmetic to each element |
| clip, floor | Limit each element to at most or at least k respectively |
| rotate | Rotate left k places |
| take, drop | Keep or discard the first k elements |
| repeat | Concatenate k copies of the list |
| append, prepend | Add k at the end or the start |
| remove, above, below | Keep values different from, greater than or less than k |
| count | Return a list containing the number of occurrences of k |

## Experiment 001 protocol

1. Initialize all weights randomly. Use 11 causal transformer blocks with width 384, six heads, tied token embeddings, 80 positions and 128 vocabulary entries.
2. Generate tasks and manuals locally as training runs. Teach the model to emit lookup requests, reorder the shuffled manual entries into an explicit mapping, and write the target program. Only generated actions and outputs contribute to the loss. Training uses supervised demonstrations and AdamW with mixed BF16 precision.
3. Freeze the model. Choose a fresh evaluation seed and do greedy decoding. The model receives a task, generates a lookup, and receives only the requested entries plus a syntax line. It generates its own mapping and code without corrective feedback, retries or token filtering. The host allocates fixed token counts based on goal length. The task already names the operations, so requesting the relevant entries is mostly copying.
4. Parse and run each program on eight hidden lists. Report exact agreement of parsed operations and operands separately from passing all eight examples. The general interpreter and expected result share the primitive operations. A second parser and executor in `rill_test.py` independently checks a subset of six operations.

The training set permits 45 of the 60 possible patterns for the first five slots. The reserved 15 place the argument immediately after the head, counting cyclically within those five slots. Held-out command pairs have matching syllable indices modulo four, a combination excluded from training. The ordinary sixth slot always holds punctuation. The stress test puts a number there. Every held-out dialect uses the same basic operations and token alphabet.

## Experiment 001 evaluation

Each training and evaluation run needs a new output directory. The default training seed is 43117. The recorded second run used 4,800 steps with 384 examples per batch. The following commands evaluate your new weights on the original tasks. Results can vary with hardware and training. To test fresh tasks, omit the seed argument on the first evaluation and use the newly generated seed from its summary for Rill.

```powershell
$seed = (Get-Content -Raw experiments/001/binding/summary.json | ConvertFrom-Json).seed
.venv\Scripts\python.exe -B evaluate.py runs/local/final.pt runs/local-eval --seed $seed
.venv\Scripts\python.exe -B rill_test.py runs/local/final.pt runs/local-eval/rill.jsonl --seed $seed
```

The metrics file records selected training steps. Its exact score uses the correct preceding tokens. Only the evaluation files measure autonomous generation. The reported token count excludes padding. Peak allocated GPU memory is PyTorch's allocation counter and excludes the CUDA context and other programs.
