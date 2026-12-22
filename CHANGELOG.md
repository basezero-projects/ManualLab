# ManualLab changes

## 0.3.0 · 2026-12-22

- Added [Experiment 003](experiments/003/README.md). Compare direct generation with repeated layers, generation of executable syntax rules and reuse of verified procedures on new goals up to 100 operations long.
- Added paired missing and incorrect manual tests for the compiler, a disk cache with admission and reload checks, and an offline procedure replay. See [the test protocol](experiments/003/METHOD.md) for the work done by the host.
- Kept the 20,102,400 parameter budget and published the predictions, including failed programs and cache misses. Checkpoints stay local.

## 0.2.0 · 2026-12-22

- Added variable-length instructions, nested expressions and the Coil manual for Experiment 002. The transformer size stays at 20,102,400 parameters.
- Kept the original six-slot tests and added paired syntax changes, hidden and incorrect rules, and two instruction lengths excluded from training.
- Added a CPU-only check that reconstructs expected source text from the manuals and compares it with each saved attempt.

## 0.1.1 · 2026-12-22

- Published the training recipe, a worked program and a lab notebook for tracking experiments. A Python recount checks the recorded results without loading a model.

## 0.1.0 · 2026-12-22

- Trained a small transformer from random initialization to request structured documentation and translate list-processing instructions into runnable programs.
- Added a test split that reserves both command spellings and instruction layouts, paired manual changes, blank and incorrect manuals, and a harder final-slot test.
- Added a hand-written Rill manual, its independent six-operation test runtime and a local command to try other programs.
- Corrected overlapping punctuation substitutions after the initial pilot and trained the second model with an explicit mapping step.
