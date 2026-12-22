# Experiment 001 · Can a 20M model use an unfamiliar programming manual?

[Lab notebook](experiments/README.md) · [Pilot records](experiments/001/pilot) · [Second run records](experiments/001/binding) · [Protocol](EXPERIMENT.md)

The frozen model wrote **559/768 (72.8%)** programs with exactly the requested instructions on dialects with unseen command spellings and syntax. With the manual withheld it got 0 exact. With incorrect definitions it got 0 exact.

The task was translating an explicit sequence of list operations into an unfamiliar dialect. The model knew 16 operations, the reference format and the six-token instruction structure. It received no worked examples from the test languages, no correct answer prefixes and no feedback during evaluation.

## Results on the same tasks

The pilot emitted a program directly after lookup. The second run first wrote a list pairing each requested operation with its two syllables. Each row covers 256 two-step, 256 three-step and 256 four-step tasks. An entry of n/a means the test ran only on the second model.

| Test | Pilot exact | Second model exact | Second model passed all 8 inputs |
|---|---:|---:|---:|
| Fresh dialect, familiar patterns | 459 | 768/768 (100.0%) | 768 |
| Only command pairs held out | n/a | 768/768 (100.0%) | 768 |
| Only syntax patterns held out | n/a | 545/768 (71.0%) | 575 |
| New syntax and command pairs | 172 | 559/768 (72.8%) | 605 |
| Swapped commands and execution order | 179 | 557/768 (72.5%) | 592 |
| Manual withheld | 0 | 0/768 (0.0%) | 0 |
| Incorrect command definitions | 0 | 0/768 (0.0%) | 11 |
| Argument in final slot | 0 | 31/768 (4.0%) | 75 |
| Repeated operation | 259 | 538/768 (70.1%) | 583 |

On **461/768 (60.0%)** pairs the model generated different, exactly correct programs for both manuals. The goal stayed fixed. The new manual reassigned the commands and reversed execution order. In the incorrect manual control only the reference changed, while the interpreter kept its original definitions.

Exact means that the decoded operations and their arguments match the goal in execution order. Other programs can pass all eight inputs by coincidence, especially after an operation empties the list. Each score uses one greedy attempt.

## Transfer by program length

| Steps | Pilot exact | Second model exact | Handwritten Rill exact |
|---|---:|---:|---:|
| 2 | 93/256 (36.3%) | 221/256 (86.3%) | 105/128 (82.0%) |
| 3 | 65/256 (25.4%) | 213/256 (83.2%) | 97/128 (75.8%) |
| 4 | 14/256 (5.5%) | 125/256 (48.8%) | 45/128 (35.2%) |

## Handwritten Rill check

An independent parser and runtime checked six operations from the Rill manual. The model reproduced 247/384 (64.3%) requested sequences. Here is the preselected three-step case. Rill executes the last instruction first.

```
multiply 3 add 2 take 3
lookup multiply add take manual
backward $tail ( $head $n ) ; add la in multiply gi at take mi eh
bind multiply gi at add la in take mi eh
write eh ( mi 3 ) ; in ( la 2 ) ; at ( gi 3 ) ; end
```

On input [4, 2, 7, 1] the expected result is [14, 8, 23]. The runtime returned [14, 8, 23]. It decoded the program as `multiply 3 add 2 take 3`.

## A failed attempt

The model correctly paired every requested operation with its two syllables on all 768 tasks with unfamiliar syntax and spellings. All 209 failures came after this mapping step. Here it correctly retrieved both spellings, then used 3 twice instead of rotating by 7.

```
append 3 rotate 7
forward [ + $tail $head $n { rotate ke og append be is
bind append be is rotate ke og
write [ + is be 3 { [ + og ke 3 { end
```

## Training record

Both transformers started with random weights on the local RTX 4090. Training used generated demonstrations, with no pretrained model or tokenizer. Timing measures the training loop. VRAM is peak PyTorch allocation.

| Run | Parameters | Nonpadding tokens | Training seconds | Peak MiB |
|---|---:|---:|---:|---:|
| Pilot | 20,096,256 | 105,753,600 | 276.04 | 4089 |
| Second | 20,102,400 | 113,817,600 | 315.53 | 5065 |

The pilot occasionally reused a punctuation mark in training. I fixed the generator, extended the context from 64 to 80 positions and changed the training schedule for the second run. Each design has one training run. The comparison cannot isolate the effect of writing out mappings. Both final evaluations use corrected manuals and identical task, lookup and response text on their shared tests.

This tests structured manual use in a small language family. It does not establish that the model can discover an algorithm, learn unfamiliar operation semantics, interpret prose or use a general-purpose programming language.

The evaluation seed was `151102581899190`.

The second checkpoint's SHA-256 is `92567cc03a1c5a36020924879d4d830a8316af4dfe185953dbb0ca2ad3283c44`.
