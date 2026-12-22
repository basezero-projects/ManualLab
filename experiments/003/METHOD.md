# How to reproduce Experiment 003

[Results](README.md) · [Plan written before training](PLAN.md) · [Environment setup](../../EXPERIMENT.md)

Run these commands from the repository root in PowerShell. Use the Python 3.12 environment from the training guide. No additional packages are needed for 003. The recount only requires the Python standard library.

```powershell
python -B verify_003.py experiments/003
```

This reconstructs expected programs independently from the manual and checks exact matches, the paired cases, the generated procedures, the admission decisions and the saved cache. It checks execution counts against recorded flags. It does not reproduce training or re-execute all eight list probes.

## Train and evaluate

Use fresh destinations. If the local Experiment 002 checkpoint is missing, train it with the first command. The two new runs each start with random weights. The baseline is used only in evaluation.

```powershell
.venv/Scripts/python.exe -B train.py runs/syntax --experiment 002
.venv/Scripts/python.exe -B train.py runs/recur --experiment 003a
.venv/Scripts/python.exe -B evaluate_repeat.py runs/recur/final.pt runs/syntax/final.pt runs/003/repeat
.venv/Scripts/python.exe -B train.py runs/compiler --experiment 003b
.venv/Scripts/python.exe -B evaluate_skills.py runs/compiler/final.pt runs/003/skills
.venv/Scripts/python.exe -B diagnose_width.py runs/compiler/final.pt runs/003/skills/width_check.jsonl
```

Compare the new summaries under `runs/003` to the [repeat](repeat/summary.json) and [skills](skills/summary.json) records. The public recount compares with the neighboring 002 evidence and checks the original baseline digest. [Checkpoint replay](../../replay_003.py) requires the exact two original 003 checkpoints, which stay local. Repeating a seed does not guarantee identical GPU results or checkpoint bytes.

Both networks have 11 distinct blocks, six attention heads, width 384, tied embeddings, 128 token IDs and 80 learned positions. Each trains on 1,843,200 examples with the same AdamW schedule, batch 384 and 4,800 steps. The models run separately. C reuses B. The [training script](../../train.py) records step, sampled batch loss, gradient norm, teacher-forced accuracy, cumulative token and target counts, padded throughput, elapsed seconds and peak allocated GPU memory. The B rows have no task length because there is no goal in their training prompts.

## A · Direct writing

[Model](../../net.py) · [Evaluation](../../evaluate_repeat.py) · [Learning curve](repeat/metrics.jsonl)

Experiment 002 at revision `7e38521` supplies the baseline. A sees the same sequence of training tasks and the same lookup, mapping and program targets. It runs blocks 1 through 4, then blocks 5 through 7 twice, then blocks 8 through 11. Both passes contribute gradients to the same weights. There are 14 block applications per forward pass. The one-pass and three-pass tests change only the number of applications at evaluation on this same checkpoint.

Use the [002 suite](../002/PLAN.md) with one greedy attempt and the same evaluation seed. Five-step tasks use the shortest rule and cap generation at the remaining context. For this length, the query and complete correct output still fit. The parser allows five operations for this test. Generation never sees the reference answer or receives a retry.

## B · Write a procedure

[Training examples and executor](../../procedures.py) · [Evaluation](../../evaluate_skills.py) · [Learning curve](skills/metrics.jsonl)

The teacher samples from the same permitted flat and nested syntax layouts as 002. Each demonstration has a manual header, a syntax line, a write marker and a target procedure. No operation names, command spellings or task arguments appear in that prompt. This task has shorter sequences, padded to 26 positions. The network generates up to 16 tokens greedily including the stop marker. In this vocabulary `empty`, `left` and `right` occupy the slots previously used for `?`, `lookup` and `bind`. Missing manual slots still use `?` on input.

The initial output is empty or contains the literal `input`. Each action inserts a field or punctuation token at either end. For training labels, the teacher reverses the prefix before the inner expression and sends it to the left. It sends the suffix to the right in order. Flat instructions use one side based on execution direction. All of that is explicit supervision. A deterministic compiler can also solve this structured format directly.

At evaluation the neural network chooses the initial output, fields, literal symbols, sides and order. The host looks up two syllables for each requested verb and supplies them with the argument. A [bounded executor](../../procedures.py) iterates over these records in goal order. It has no access to the syntax rule, direction, teacher or parser. It cannot choose a different procedure after seeing the result. Invalid bytecode emits no program. Each valid result goes to the separate [parser and list interpreter](../../machine.py).

The 002 tasks use the same goals, layouts and relevant spellings. `no_rule` leaves the mode and slot count visible. `wrong_rule` supplies the alternate rule while scoring against the original. For 8, 16, 32 and 100 steps, reuse the syntax lines from the four-step tests with fresh goals and glossaries. Sample verbs with replacement. Set the first two repeat arguments to 2 and later repeats to 1 to bound growth. Abort list execution over 65,536 items. All three families share the same 256 goals at each length. The long tests measure repeated use of the same procedures across lengths, not thousands of independent syntax discoveries.

### Additional width check after the planned runs

The [diagnostic](../../diagnose_width.py) keeps B frozen and uses one fixed task, `add 3 multiply 2 subtract 5`, with spellings `ba af`, `be ag` and `bi ah`. Try all 24 permutations of the four nested fields. Then insert each of 16 punctuation tokens in each of five positions per permutation. This gives 24 short rules and 1,920 longer ones. The length and presence of punctuation change together. The longer set includes 160 reserved layouts with punctuation and 1,760 permitted during training. This check was added after seeing the bare-rule failure and is separate from the planned scores.

## C · Save and reload

[Storage and admission](../../skill_bank.py) · [All candidates](skills/admission.jsonl) · [Saved procedures](skills/skills.json)

Compile each distinct four-step syntax line from the three long-test families once with the frozen B model. Score each candidate by parsing its output on independent one-step and three-step probes with a separate glossary. Both must recover the exact requested operations and arguments. No long test goal or answer participates in admission. The parser is an external source of correctness. Two probes cannot prove general correctness.

Save accepted instructions as integer arrays keyed by the full syntax line, including punctuation and direction. Load the JSON file into a new dictionary and repeat validation. A miss produces an empty program. The changed-key check swaps the last two slots and counts distinct resulting keys absent from the candidate set. The corruption test loads a truncated procedure from a separate file. Neither control changes the saved file.

The timing table in the summary uses milliseconds for each batch of 256. Decoding includes assembling prompted batches by width and transferring results to the CPU. Warm lookup uses an already loaded dictionary. Both paths include separate timings for constructing records and emitting tokens. Neither time includes generating cases, scoring outputs, loading the checkpoint or writing evidence. The cold cache measurement separates generation, validation with writing, and reload with revalidation. These are single measurements on a working desktop.

## Reading the traces

Join rows by `(n, id)` within each test. The `repeat` folder includes the nine 002 test names plus `pass1_*`, `pass3_*`, `baseline_five` and `recurrent_five`. The `skills` folder includes the nine tests, `long_*` predictions and `reuse_*` outputs. Each reuse row inherits its task, glossary and rule from the matching long row. Use its rule to find the saved procedure. The generated code is retained even when it fails. An exact match requires the right operations, order and arguments. Passing all eight list inputs alone is weaker because two different programs can produce the same list.
