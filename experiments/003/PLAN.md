# Experiment 003 · Repeat, compile, reuse

Written before training on 2026-12-22. Baseline 7e38521. Use the final checkpoint from one initialization per design. No retries, tuning on evaluation results or best-checkpoint selection. Keep 20,102,400 parameters per model, seed 43117, AdamW, BF16, 4,800 updates and 384 examples per update on one RTX 4090. Match the nine Experiment 002 tests, seed 151102581899190, with 256 goals each at lengths 2, 3 and 4. The main scores are exact programs on the held-out nested family and the punctuation-free rule. Include failures in every denominator.

## A · Does repeating a block help direct generation?

Repeat blocks 5 through 7 once in both training and inference. Use exactly the Experiment 002 data stream and compare against its 11-block checkpoint. This costs three extra block applications per pass. Also test that same recurrent checkpoint with one and three passes through the middle group on the two main tests. Compare both architectures on five-step bare programs, beyond training but still within 80 positions. Do not count longer tasks that cannot fit as failures.

## B · Can the network produce a procedure?

Train a fresh ordinary 11-block model on rule-to-bytecode demonstrations from the training grammar split of Experiment 002. The network sees only the syntax line. It must generate initialization and a sequence of front/back insertions of fields and literals for a generic loop over records. The executor cannot inspect the rule. The host supplies the requested fields by dictionary lookup. This removes the learned lookup and mapping tasks and explicitly teaches a representation of the solution. It tests supervised compilation, not spontaneous discovery. Score one greedy procedure per task, including missing and incorrect rule controls. Measure transfer to lengths 8, 16, 32 and 100 on held-out nested, bare and original novel flat rules. Hold operation sequences and spellings fixed across those three groups at each length. Use fresh goals with replacement and limit repeat expansion for safe execution.

## C · Can verified procedures survive reuse?

Use the frozen B model on the GPU to compile each distinct syntax line from the four-step novel, reserved nested and bare tests. Admit only candidates that pass separate short probes. Persist bytecode, reload from disk, and try the same long tasks as B with new command spellings. Count misses and rejections as failures. Report unique rules, acceptance, hits, exact programs, neural calls avoided and behavior on changed keys and damaged entries. No gold correction, fallback generation or access to long test answers during admission. A warm hit should need no neural inference. Time compilation and reuse separately. Compare with uncached generation and report host work.

Record the predictions, training curves, checkpoint digests and test code. Check the results independently against the manuals. A long result tests the complete system including its external loop and memory. It does not extend the transformer's context.
