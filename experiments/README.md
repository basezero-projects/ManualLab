# Lab notebook

Each experiment gets a numbered folder so that a new run never overwrites an earlier result. The primary score is exact agreement with the requested operations, arguments and execution order on a single attempt.

| Experiment | Date | Training approach | New syntax and spellings | Final slot test | Evidence |
| --- | --- | --- | ---: | ---: | --- |
| [001](../RESULTS.md) | 2026-12-22 | Pilot, write code immediately | 172/768 | 0/768 | [Summary](001/pilot/summary.json) · [Predictions](001/pilot/novel.jsonl) |
| [001](../RESULTS.md) | 2026-12-22 | Write mappings before code | 559/768 | 31/768 | [Summary](001/binding/summary.json) · [Predictions](001/binding/novel.jsonl) |

## 001 · Reading a new manual

**Question.** Can a small transformer translate familiar operations into a dialect that uses unfamiliar command spellings and syntax?

**Finding.** With the second model, every operation was matched to its two syllables correctly. The model still made mistakes placing those syllables and the numbers into a program. Look at the [same first task in the pilot](001/pilot/novel.jsonl#L1) and [in the second run](001/binding/novel.jsonl#L1). The pilot repeated 6 where it needed 3.

**Limits.** The two models received the same test cases. Their training schedules, context lengths and punctuation generation differed. One run per design cannot establish which change helped. The pilot's exploratory 384-case check used a separate seed. The table reports only the final matched comparison.

### Recount the evidence

From the repository root, run `python verify_results.py experiments/001` with Python 3.12. The script recounts the saved verdicts, checks the paired goals and manual entries, and compares the totals to the summaries. It also checks the recorded mappings and the Rill interpreter's decoded sequences. Recounting a trace does not rerun inference or certify the original interpreter. [Training and evaluation](../EXPERIMENT.md) cover those steps.

Each JSONL line represents one trial. The pair `(n, id)` identifies the program length and sample number. The traces preserve the model's query, response from the manual and generated program. The second run includes the intermediate mappings. Each summary records the seeds, model size, checkpoint digest, GPU, timing and outcome counts. The separate [Rill trace](001/binding/rill.jsonl) records individual programs, their interpreted steps and output.

| File | What changes |
| --- | --- |
| `familiar.jsonl` | New dialect with familiar spellings and syntax families |
| `spelling_only.jsonl`, `syntax_only.jsonl` | Reserve one feature at a time in the second run |
| `novel.jsonl` | Reserve both features |
| `paired.jsonl` | Reassign the commands and reverse execution for the same goals |
| `blank.jsonl`, `wrong_manual.jsonl` | Hide the reference or give definitions for a different dialect |
| `moved_delimiter.jsonl` | Swap the argument and the last punctuation mark |
| `repeated_verb.jsonl` | Repeat the first operation as the last step |
| `metrics.jsonl` | Training samples, scored using correct previous tokens |

### Recording the next experiment

1. Write down the question, comparison, primary score and reserved cases before training. Use a fresh folder such as `experiments/002/`.
2. Record the source revision, training settings, environment, seeds, checkpoint digest and any changes from the baseline. Keep weights and temporary files under `runs/`.
3. Save a summary and the raw successes and failures for each run. Remove machine-specific paths and process IDs. Compare models on matching goals and show separate counts by program length.
4. Check the scores against the traces and add a dated row here. Preserve earlier results. Record any change to the test protocol before comparing different experiments.

The next open question is whether varying instruction lengths and slot positions during training helps on completely reserved layouts.
