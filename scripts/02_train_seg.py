"""
02_train_seg.py  -  train the subset-robust segmenter (weeks 2-3).

Kaggle: GPU (T4 x2 or P100), Internet on, attach gliomacache. Run with "Save & Run All":
    !python scripts/02_train_seg.py --model segresnet --epochs 300
Resume in a new session: attach the previous version's output as input, then add
    --resume /kaggle/input/<previous-output>/runs/<name>/last.pt

Every epoch: random 128^3 crop, random sequence subset (all 15 equally likely), Dice+BCE.
Every --val-every epochs: sliding-window Dice per region on the validation patients, for the
full exam and for every single-sequence exam. Saves last.pt every epoch, best.pt on best full-exam Dice.
Stops cleanly before --max-hours so a 12-hour Kaggle session never kills it mid-save.
"""

import argparse, json, os, sys, time
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.dataset import (GliomaDataset, find_cache, load_splits, worker_init_fn, release_memory,
                              SUBSETS, FULL, REGIONS, subset_name)
from monai.networks.nets import SegResNet, UNet
from monai.losses import DiceCELoss
from monai.inferers import sliding_window_inference

p = argparse.ArgumentParser()
p.add_argument("--model", default="segresnet", choices=["segresnet", "unet"])
p.add_argument("--epochs", type=int, default=300)
p.add_argument("--batch", type=int, default=2)
p.add_argument("--crop", type=int, default=128)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--val-every", type=int, default=5)
p.add_argument("--val-max", type=int, default=0, help="limit validation patients (0 = all)")
p.add_argument("--workers", type=int, default=4)
p.add_argument("--max-hours", type=float, default=11.3)
p.add_argument("--resume", default="", help="path to last.pt, or 'auto' (this run's last.pt, else one under /kaggle/input)")
p.add_argument("--chunk", type=int, default=0, help="exit after this many epochs (fresh process = RAM reset); rerun with --resume auto")
p.add_argument("--out", default="/kaggle/working/runs")
p.add_argument("--name", default="")
p.add_argument("--seed", type=int, default=42)
p.add_argument("--wandb", action="store_true")
p.add_argument("--smoke", action="store_true", help="tiny run to check everything works")
a = p.parse_args()
if a.smoke:
    a.epochs, a.crop, a.val_every, a.val_max, a.batch = 2, 64, 1, 2, 1

t0 = time.time()
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cache = find_cache()
splits = load_splits(cache)
train_ids = splits["train"][:4] if a.smoke else splits["train"]
val_ids = splits["val"][: a.val_max] if a.val_max else splits["val"]
name = a.name or f"seg_{a.model}"
run = os.path.join(a.out, name); os.makedirs(run, exist_ok=True)
json.dump(vars(a), open(f"{run}/config.json", "w"), indent=1)


def build(model):
    if model == "segresnet":
        return SegResNet(spatial_dims=3, in_channels=8, out_channels=3, init_filters=16,
                         blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1), dropout_prob=0.2)
    return UNet(spatial_dims=3, in_channels=8, out_channels=3, channels=(16, 32, 64, 128, 256),
                strides=(2, 2, 2, 2), num_res_units=2, dropout=0.2)


net = build(a.model).to(dev)
multi = torch.cuda.device_count() > 1
if multi:
    net = torch.nn.DataParallel(net)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
loss_fn = DiceCELoss(sigmoid=True, smooth_nr=1e-5, smooth_dr=1e-5)
start, best, history = 0, -1.0, []

if a.resume == "auto":
    import glob
    cands = [f"{run}/last.pt"] + sorted(glob.glob(f"/kaggle/input/**/runs/{name}/last.pt", recursive=True))
    a.resume = next((c for c in cands if os.path.exists(c)), "")
    print("resume auto ->", a.resume or "nothing found, starting fresh")
if a.resume:
    ck = torch.load(a.resume, map_location=dev, weights_only=False)
    (net.module if multi else net).load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
    start, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
    print(f"resumed from epoch {start}, best full-exam Dice {best:.4f}")

train_dl = DataLoader(GliomaDataset(cache, train_ids, "train", crop=(a.crop,) * 3, seed=a.seed),
                      batch_size=a.batch, shuffle=True, num_workers=a.workers,
                      worker_init_fn=worker_init_fn, pin_memory=True, drop_last=True,
                      persistent_workers=False)          # fresh workers each epoch: no slow memory build-up

wb = None
if a.wandb:
    import wandb
    wb = wandb.init(project="imagine-then-scan", name=name, config=vars(a), resume="allow")


def dice(pred, true):
    """Per-region Dice for one volume; both empty -> 1, one empty -> 0."""
    out = []
    for r in range(pred.shape[0]):
        p_, t_ = pred[r], true[r]
        s = p_.sum() + t_.sum()
        out.append(1.0 if s == 0 else float(2 * (p_ * t_).sum() / s))
    return out


@torch.no_grad()
def validate(subsets):
    net.eval()
    res = {}
    for sub in subsets:
        ds = GliomaDataset(cache, val_ids, "eval", subset=sub)
        scores = []
        for i in range(len(ds)):
            item = ds[i]
            x = item["image"][None].to(dev)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                logits = sliding_window_inference(x, (a.crop,) * 3, 2, net, overlap=0.5)
            pred = (torch.sigmoid(logits[0]) > 0.5).float()
            pred[1] *= pred[0]; pred[2] *= pred[1]          # nesting: ET <= TC <= WT
            scores.append(dice(pred.cpu().numpy(), item["label"].numpy()))
        res[subset_name(sub)] = dict(zip(REGIONS, np.mean(scores, 0).round(4).tolist()))
        del ds; release_memory()
    net.train()
    return res


def ram_gb():
    """Memory used by this process and its data-loader workers, in GB (Linux /proc)."""
    total = 0
    for pid in [os.getpid()] + [int(x) for x in os.popen(f"pgrep -P {os.getpid()}").read().split()]:
        try:
            total += int(open(f"/proc/{pid}/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except OSError:
            pass
    return round(total / 1e9, 2)


def save(path, epoch):
    torch.save({"model": (net.module if multi else net).state_dict(), "opt": opt.state_dict(),
                "sched": sched.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                "best": best, "history": history, "config": vars(a)}, path)


VAL_SUBSETS = [FULL, (0,), (1,), (2,), (3,)]
print(f"device {dev} x{max(torch.cuda.device_count(), 1)} | train {len(train_ids)} | val {len(val_ids)} | run {run}")
net.train()
done_here = 0
if start >= a.epochs:
    print("already finished"); sys.exit(0)
for epoch in range(start, a.epochs):
    te, losses = time.time(), []
    for batch in train_dl:
        x, y = batch["image"].to(dev, non_blocking=True), batch["label"].to(dev, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            loss = loss_fn(net(x), y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        losses.append(loss.item())
    sched.step()
    release_memory()
    rec = {"epoch": epoch, "loss": float(np.mean(losses)), "lr": sched.get_last_lr()[0],
           "epoch_min": round((time.time() - te) / 60, 2), "ram_gb": ram_gb()}

    if (epoch + 1) % a.val_every == 0 or epoch == a.epochs - 1:
        v = validate(VAL_SUBSETS)
        rec["val"] = v
        full = float(np.mean(list(v["t1+t1ce+t2+flair"].values())))
        rec["val_full_mean"] = full
        if full > best:
            best = full; save(f"{run}/best.pt", epoch)
        print(f"  val full {v['t1+t1ce+t2+flair']} | t1ce only {v['t1ce']} | flair only {v['flair']}")

    history.append(rec); save(f"{run}/last.pt", epoch)
    json.dump(history, open(f"{run}/history.json", "w"), indent=1)
    print(f"epoch {epoch+1}/{a.epochs} loss {rec['loss']:.4f} lr {rec['lr']:.2e} "
          f"{rec['epoch_min']} min | RAM {rec['ram_gb']} GB | best {best:.4f} | {(time.time()-t0)/3600:.2f} h", flush=True)
    if wb:
        wb.log({k: v for k, v in rec.items() if k != "val"} |
               {f"val/{s}/{r}": d for s, rr in rec.get("val", {}).items() for r, d in rr.items()})

    done_here += 1
    if a.chunk and done_here >= a.chunk and epoch + 1 < a.epochs:
        print(f"chunk of {a.chunk} epochs done; continue with --resume auto"); sys.exit(0)
    if (time.time() - t0) / 3600 > a.max_hours:
        print(f"time limit: stopping after epoch {epoch+1}. Resume with --resume {run}/last.pt"); break

print("done. best full-exam mean Dice:", round(best, 4))
