# Training and testing ManualLab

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

If you already trained a model through the README, skip setup and training. The last command prints the query, manual excerpt, generated mapping, program and executed result. The repository contains the second model's training recipe. Both checkpoints stay local. The pilot is preserved as recorded evidence only.

## How to read a manual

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

## Protocol

1. Initialize all weights randomly. Use 11 causal transformer blocks with width 384, six heads, tied token embeddings, 80 positions and 128 vocabulary entries.
2. Generate tasks and manuals locally as training runs. Teach the model to emit lookup requests, reorder the shuffled manual entries into an explicit mapping, and write the target program. Only generated actions and outputs contribute to the loss. Training uses supervised demonstrations and AdamW with mixed BF16 precision.
3. Freeze the model. Choose a fresh evaluation seed and do greedy decoding. The model receives a task, generates a lookup, and receives only the requested entries plus a syntax line. It generates its own mapping and code without corrective feedback, retries or token filtering. The host allocates fixed token counts based on goal length. The task already names the operations, so requesting the relevant entries is mostly copying.
4. Parse and run each program on eight hidden lists. Report exact agreement of parsed operations and operands separately from passing all eight examples. The general interpreter and expected result share the primitive operations. A second parser and executor in `rill_test.py` independently checks a subset of six operations.

The training set permits 45 of the 60 possible patterns for the first five slots. The reserved 15 place the argument immediately after the head, counting cyclically within those five slots. Held-out command pairs have matching syllable indices modulo four, a combination excluded from training. The ordinary sixth slot always holds punctuation. The stress test puts a number there. Every held-out dialect uses the same basic operations and token alphabet.

## Verification and new runs

Each training and evaluation run needs a new output directory. The default training seed is 43117. The recorded second run used 4,800 steps with 384 examples per batch. The following commands evaluate your new weights on the original tasks. Results can vary with hardware and training. To test fresh tasks, omit the seed argument on the first evaluation and use the newly generated seed from its summary for Rill.

```powershell
$seed = (Get-Content -Raw experiments/001/binding/summary.json | ConvertFrom-Json).seed
.venv\Scripts\python.exe -B evaluate.py runs/local/final.pt runs/local-eval --seed $seed
.venv\Scripts\python.exe -B rill_test.py runs/local/final.pt runs/local-eval/rill.jsonl --seed $seed
```

The metrics file records selected training steps. Its exact score uses the correct preceding tokens. Only the evaluation files measure autonomous generation. The reported token count excludes padding. Peak allocated GPU memory is PyTorch's allocation counter and excludes the CUDA context and other programs.
