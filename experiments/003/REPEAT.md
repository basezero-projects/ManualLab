# 003A · Running the middle layers twice

[Experiment 003](README.md) · [Method](METHOD.md) · [Recorded counts](repeat/summary.json) · [Training log](repeat/metrics.jsonl)

**On the reserved nested layouts, the recurrent model fixed 81 cases the baseline missed and broke 5 it had right.** The net change was 76 more exact programs on 768 matched tasks. On punctuation-free programs the trade went the other way. It fixed 23 and lost 91.

## Where the extra computation helped

Every row has the same 256 tasks per length. The baseline comes from [Experiment 002](../002/README.md). Only the middle block group repeats. All weights start from the same seed and train on the same stream.

| Test | 002 exact | A, 2 steps | A, 3 steps | A, 4 steps | A exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Novel flat](repeat/novel.jsonl) | 768 | 256 | 256 | 256 | 768 |
| [Final argument](repeat/moved_delimiter.jsonl) | 768 | 256 | 256 | 256 | 768 |
| [Five slots, flat](repeat/flat_five.jsonl) | 691 | 256 | 256 | 2 | 514 |
| [Familiar nesting](repeat/nested_seen.jsonl) | 768 | 256 | 255 | 254 | 765 |
| [Reserved nesting](repeat/nested_new.jsonl) | 652 | 255 | 256 | 217 | **728** |
| [Alternate nested rule](repeat/alternate.jsonl) | 661 | 255 | 256 | 219 | 730 |
| [Hidden rule](repeat/no_rule.jsonl) | 0 | 0 | 0 | 0 | 0 |
| [Wrong rule](repeat/wrong_rule.jsonl) | 0 | 0 | 0 | 0 | 0 |
| [No punctuation](repeat/bare.jsonl) | 223 | 153 | 2 | 0 | **155** |

Only 2 of the recurrent model's 40 misses on reserved nesting failed to parse. The other 38 decoded to different operations or arguments. Ten of those still passed all eight list inputs. In 002, 91 of 116 misses failed to parse. The stronger syntax score still leaves a risk of valid programs that do the wrong thing.

## What happens if I repeat it again?

The same frozen checkpoint was trained with two passes. Changing the pass count at inference changes what later layers receive. The one-pass setting below uses the recurrent weights, separate from the original 002 model.

| Passes through blocks 5 to 7 | Block applications | Reserved nesting | No punctuation |
| ---: | ---: | ---: | ---: |
| 1 | 11 | [512/768](repeat/pass1_nested_new.jsonl) | [45/768](repeat/pass1_bare.jsonl) |
| 2 | 14 | [728/768](repeat/nested_new.jsonl) | [155/768](repeat/bare.jsonl) |
| 3 | 17 | [733/768](repeat/pass3_nested_new.jsonl) | [130/768](repeat/pass3_bare.jsonl) |

The third pass added five exact matches on reserved nesting and lost 25 on the shortest rule. One run cannot establish a reliable benefit from the third pass.

## The five-step failure started before translation

Both [002](repeat/baseline_five.jsonl) and [003A](repeat/recurrent_five.jsonl) got **0/256**. In every case the lookup was malformed. The host returned an entirely blank reference even though the correct sequence would fit in context. The first example asked for five operations.

```text
Goal       multiply 6 append 2 above 3 prepend 2 rotate 8
Expected   lookup multiply append above prepend rotate manual
Both sent  lookup multiply prepend manual prepend manual prepend
```

This is a failure of the whole pipeline. It leaves open how well direct generation would work at this length given a valid reference. B changes both the lookup path and what the model writes, so it cannot isolate either effect on its own.
