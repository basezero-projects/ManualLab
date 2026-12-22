"""A single-GPU supervised training run. Never reads an existing model."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from net import Model
from world import VOCAB, demo


def run(out, steps=4800, batch=384, seed=43117, experiment="001"):
    out.mkdir(exist_ok=False, parents=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    assert torch.cuda.is_bf16_supported()
    model = Model(passes=2 if experiment == "003a" else 1).cuda()
    start = time.perf_counter()
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.0005, fused=True, betas=(0.9, 0.95), weight_decay=0.05
    )
    meta = {
        "seed": seed,
        "batch": batch,
        "steps": steps,
        "params": sum(p.numel() for p in model.parameters()),
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "experiment": experiment,
        "passes": model.passes,
    }
    print(json.dumps(meta), flush=True)
    log = (out / "metrics.jsonl").open("x", encoding="utf8")
    total = supervised = 0
    for step in range(1, steps + 1):
        scale = min(step / 160, 1.0)
        scale *= 0.55 + 0.45 * math.cos(math.pi * step / steps)
        opt.param_groups[0]["lr"] = 0.0005 * scale
        n = (2, 3, 4, 4)[step % 4]
        if experiment == "003b":
            from procedures import demonstrations

            examples = demonstrations(rng, batch)
        else:
            examples = demo(rng, batch, n, varied=experiment in ("002", "003a"))
        total += int(np.count_nonzero(examples[0]))
        supervised += int((examples[1] != -100).sum())
        x, y = torch.from_numpy(examples).cuda(non_blocking=True).unbind()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, VOCAB), y.flatten())
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step in (1, 10, 50, steps) or step % 100 in (0, 1, 2):
            acc = ((logits.argmax(-1) == y) | (y == -100)).all(-1).float().mean().item()
            seconds = time.perf_counter() - start
            row = {
                "step": step,
                "n": None if experiment == "003b" else n,
                "loss": round(loss.item(), 6),
                "grad": round(norm.item(), 5),
                "training_exact": round(acc, 4),
                "tokens": total,
                "targets": supervised,
                "padded_tps": round(batch * step * x.shape[1] / seconds),
                "seconds": round(seconds, 2),
                "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20),
            }
            print(json.dumps(row), file=log, flush=True)
            print(json.dumps(row), flush=True)
            if not math.isfinite(norm.item()):
                raise ArithmeticError("Nonfinite gradient")
        if step in (500, steps) or step % 1000 == 0:
            name = "final.pt" if step == steps else "progress.pt"
            tmp = out / (name + ".tmp")
            torch.save({"meta": meta, "stats": row, "model": model.state_dict()}, tmp)
            os.replace(tmp, out / name)
    log.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument(
        "--experiment", choices=("001", "002", "003a", "003b"), default="001"
    )
    ap.add_argument("--steps", type=int, default=4800)
    ap.add_argument("--batch", type=int, default=384)
    ap.add_argument("--seed", type=int, default=43117)
    run(**vars(ap.parse_args()))
