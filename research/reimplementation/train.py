"""Train I3D / Swin3D-T / SPOTER on the VSL400 signer split. Single GPU or `torchrun --nproc_per_node 4`.

Selects the checkpoint on val (front by default), then scores it on every val view in --eval-views.
Resumes from <out>/last.pt automatically, so a Kaggle restart only loses the current epoch.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler

from data import load_poses, select_k, PoseDS, VideoDS, pad_collate, read_rows
from models import build

DEFAULTS = {  # model: (frames, batch per GPU, lr, weight decay, epochs)
    "i3d": dict(frames=16, bs=16, lr=1e-4, wd=1e-4, epochs=40),
    "swin3d_t": dict(frames=16, bs=8, lr=1e-4, wd=0.02, epochs=40),
    "spoter": dict(frames=0, bs=64, lr=3e-4, wd=1e-4, epochs=150),
}
NORM = {  # (mean, std) applied to [0, 1] RGB
    "i3d": ([0.5] * 3, [0.5] * 3),  # -> [-1, 1]
    "swin3d_t": ([0.43216, 0.394666, 0.37645], [0.22803, 0.22145, 0.216989]),
}


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(DEFAULTS))
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", help="pretrained Kinetics state_dict (RGB models)")
    ap.add_argument("--train-views", default="front")
    ap.add_argument("--select-view", default="front")
    ap.add_argument("--eval-views", default="front,left,right")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--warmup", type=float, default=2, help="epochs")
    ap.add_argument("--patience", type=int, default=10, help="in evaluations")
    ap.add_argument("--limit", type=int, default=0, help="debug: rows per split")
    ap.add_argument("--k", type=int, default=0, help="low-template: k train takes per label (0 = all)")
    ap.add_argument("--steps", type=int, default=0, help="optimizer-step budget; overrides --epochs")
    ap.add_argument("--evals", type=int, default=0, help="validate about this many times (0 = every epoch)")
    for k, v in DEFAULTS["i3d"].items():
        ap.add_argument(f"--{k}", type=type(v))
    a = ap.parse_args()
    for k, v in DEFAULTS[a.model].items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    return a


def main():
    a = args()
    ddp = "LOCAL_RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
    rank, world = (dist.get_rank(), dist.get_world_size()) if ddp else (0, 1)
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(dev)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def log(*m):
        if rank == 0:
            line = time.strftime("%H:%M:%S ") + " ".join(map(str, m))
            print(line, flush=True)
            with open(out / "log.txt", "a") as f:
                f.write(line + "\n")

    pose = a.model == "spoter"
    poses = None
    if pose:
        poses = load_poses(a.data)

    def dataset(split, views, train):
        rows = read_rows(a.data, split, views.split(","))
        rows = select_k(rows, a.k) if a.k and split == "train" else rows
        rows = rows[: a.limit] if a.limit else rows
        return PoseDS(a.data, rows, train, poses=poses) if pose else VideoDS(a.data, rows, a.frames, train)

    train_ds = dataset("train", a.train_views, True)
    sampler = DistributedSampler(train_ds, seed=0) if ddp else None
    kw = dict(num_workers=a.workers, pin_memory=True, persistent_workers=a.workers > 0,
              collate_fn=pad_collate if pose else None)
    train_dl = DataLoader(train_ds, a.bs, sampler=sampler, shuffle=sampler is None, drop_last=True, **kw)

    if a.steps:
        a.epochs = math.ceil(a.steps / len(train_dl))
    eval_every = max(1, a.epochs // a.evals) if a.evals else 1
    if rank == 0 and a.k:
        json.dump(sorted(r["key"] for r in train_ds.rows), open(out / "train_keys.json", "w"))
    model = build(a.model, 400, a.weights).to(dev)
    raw = model
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[dev.index])
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=a.wd)
    steps, warm = a.epochs * len(train_dl), max(int(a.warmup * len(train_dl)), int(0.05 * a.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    if not pose:
        mean, std = (torch.tensor(v, device=dev).view(1, 1, 3, 1, 1) for v in NORM[a.model])

    def forward(x):
        net = model if raw.training else raw  # eval bypasses DDP: shards differ in size
        with torch.autocast("cuda", torch.bfloat16):
            if pose:
                x, mask = x
                return net(x.to(dev, non_blocking=True), mask.to(dev, non_blocking=True)).float()
            x = (x.to(dev, non_blocking=True).float() / 255 - mean) / std
            return net(x).float()

    @torch.no_grad()
    def evaluate(view):
        """Every rank scores a strided shard; rank 0 gets all logits in dataset order."""
        raw.eval()
        ds = dataset("val", view, False)
        idx = list(range(rank, len(ds), world))
        dl = DataLoader(torch.utils.data.Subset(ds, idx), a.bs, **kw | dict(persistent_workers=False))
        logits = torch.cat([forward(x).cpu() for x, _ in dl]) if idx else torch.zeros(0, 400)
        parts = [None] * world
        dist.all_gather_object(parts, (idx, logits)) if ddp else parts.__setitem__(0, (idx, logits))
        raw.train()
        order = np.concatenate([p[0] for p in parts]).astype(int)
        full = torch.cat([p[1] for p in parts])[np.argsort(order)]
        y = torch.tensor([r["label"] for r in ds.rows])
        top5 = full.topk(5, 1).indices
        res = dict(view=view, n=len(y), top1=(top5[:, 0] == y).float().mean().item(),
                   top5=(top5 == y[:, None]).any(1).float().mean().item())
        return res, full.numpy(), ds.rows

    start, best, bad = 0, -1.0, 0
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        raw.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), sched.load_state_dict(ck["sched"])
        start, best, bad = ck["epoch"] + 1, ck["best"], ck["bad"]
        log("resumed at epoch", start, "best", best)
    log(vars(a), "train clips", len(train_ds), "steps/epoch", len(train_dl), "world", world)

    for epoch in range(start, a.epochs):
        if sampler:
            sampler.set_epoch(epoch)
        t0, tot, n, correct = time.time(), 0.0, 0, 0
        for i, (x, y) in enumerate(train_dl):
            y = y.to(dev, non_blocking=True)
            logits = forward(x)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot, n, correct = tot + loss.item() * len(y), n + len(y), correct + (logits.argmax(1) == y).sum().item()
            if i % 100 == 0:
                log(f"ep {epoch} it {i}/{len(train_dl)} loss {loss.item():.3f} lr {sched.get_last_lr()[0]:.2e}")
        if (epoch + 1) % eval_every and epoch + 1 < a.epochs:
            continue
        res, _, _ = evaluate(a.select_view)
        improved = res["top1"] > best
        best, bad = (res["top1"], 0) if improved else (best, bad + 1)
        log(f"epoch {epoch} train_loss {tot / n:.3f} train_acc {correct / n:.3f} val_{a.select_view} "
            f"top1 {res['top1']:.4f} top5 {res['top5']:.4f} best {best:.4f} ({time.time() - t0:.0f}s)")
        if rank == 0:
            if improved:
                torch.save(raw.state_dict(), out / "best.pt")
            ck = dict(model=raw.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                      epoch=epoch, best=best, bad=bad)
            torch.save(ck, out / "last.tmp")
            os.replace(out / "last.tmp", out / "last.pt")
        if bad >= a.patience:
            log("early stop")
            break

    if ddp:
        dist.barrier()
    raw.load_state_dict(torch.load(out / "best.pt", map_location="cpu", weights_only=True))
    results = []
    for view in a.eval_views.split(","):
        res, logits, rows = evaluate(view)
        results.append(res)
        log("best checkpoint", res)
        if rank == 0:
            np.savez_compressed(out / f"val_{view}_logits.npz", logits=logits.astype(np.float16),
                                keys=[r["key"] for r in rows], labels=[r["label"] for r in rows],
                                signers=[r["signer"] for r in rows])
    if rank == 0:
        json.dump(dict(args=vars(a), best_select_top1=best, val=results), open(out / "metrics.json", "w"), indent=1)
        (out / "DONE").touch()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
