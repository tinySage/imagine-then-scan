"""
04_train_ae.py  -  3D KL autoencoder for the generator (week 4).

Compresses one MRI sequence crop of 128^3 to a latent of 4 x 32^3. One shared autoencoder for all
four sequences; the diffusion model (05) works in this latent space.

Kaggle: GPU T4 x2 (or P100), Internet on (perceptual-loss weights download once), attach gliomacache.
    !python scripts/04_train_ae.py --smoke
    !python scripts/04_train_ae.py --epochs 150
Resume like 02: attach the previous version's output and pass --resume <path>/runs/ae/last.pt

Loss = L1 + 1e-6 * KL + 0.3 * perceptual (2.5D, SqueezeNet) + 0.01 * adversarial (after --adv-start).
Validation every --val-every epochs: SSIM and PSNR inside the brain on validation patients, all sequences.
Gate for week 4: validation SSIM >= 0.90.
"""

import argparse, json, os, sys, time
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.dataset import find_cache, load_splits, load_case, random_crop, pad_to, worker_init_fn, release_memory, SEQS
from monai.networks.nets import AutoencoderKL, PatchDiscriminator
from monai.losses import PatchAdversarialLoss

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=150)
p.add_argument("--crop", type=int, default=128)
p.add_argument("--batch", type=int, default=2)
p.add_argument("--per-patient", type=int, default=4, help="random crops per patient per epoch")
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--adv-start", type=int, default=20)
p.add_argument("--no-perceptual", action="store_true")
p.add_argument("--val-every", type=int, default=5)
p.add_argument("--val-max", type=int, default=12)
p.add_argument("--workers", type=int, default=4)
p.add_argument("--max-hours", type=float, default=11.3)
p.add_argument("--resume", default="")
p.add_argument("--out", default="/kaggle/working/runs")
p.add_argument("--seed", type=int, default=42)
p.add_argument("--smoke", action="store_true")
a = p.parse_args()
if a.smoke:
    a.epochs, a.crop, a.val_every, a.val_max, a.batch, a.per_patient, a.adv_start = 2, 64, 1, 2, 1, 1, 1

t0 = time.time()
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cache = find_cache(); sp = load_splits(cache)
train_ids = sp["train"][:4] if a.smoke else sp["train"]
val_ids = sp["val"][: a.val_max]
run = os.path.join(a.out, "ae"); os.makedirs(run, exist_ok=True)
json.dump(vars(a), open(f"{run}/config.json", "w"), indent=1)
CLIP = (-5.0, 10.0)                     # z-scored intensities, rare outliers clipped


def build_ae():
    return AutoencoderKL(spatial_dims=3, in_channels=1, out_channels=1, channels=(32, 64, 64),
                         latent_channels=4, num_res_blocks=1, norm_num_groups=16,
                         attention_levels=(False, False, False),
                         with_encoder_nonlocal_attn=False, with_decoder_nonlocal_attn=False)


class SeqCrops(Dataset):
    """One random sequence, one random 128^3 crop (tumour-biased) per item."""
    def __init__(self, ids, n, crop, seed):
        self.ids, self.n, self.crop = ids, n, (crop,) * 3
        self.rng = np.random.default_rng(seed)
    def __len__(self):
        return len(self.ids) * self.n
    def __getitem__(self, i):
        img, lab = load_case(cache, self.ids[i % len(self.ids)])
        regions = (lab > 0)[None].astype(np.float32)
        img, _ = random_crop(img, regions, self.crop, self.rng)
        x = img[self.rng.integers(4)][None]
        for ax in (1, 2, 3):
            if self.rng.random() < 0.5:
                x = np.flip(x, ax)
        return torch.from_numpy(np.clip(np.ascontiguousarray(x), *CLIP).astype(np.float32))


ae = build_ae().to(dev)
disc = PatchDiscriminator(spatial_dims=3, num_layers_d=3, channels=32, in_channels=1, out_channels=1).to(dev)
perc = None
if not a.no_perceptual:
    try:
        from monai.losses import PerceptualLoss
        perc = PerceptualLoss(spatial_dims=3, network_type="squeeze", is_fake_3d=True, fake_3d_ratio=0.2).to(dev)
    except Exception as e:                                   # no internet / no weights: train without it
        print("perceptual loss unavailable, continuing without it:", type(e).__name__, e)
adv = PatchAdversarialLoss(criterion="least_squares")
opt_g = torch.optim.Adam(ae.parameters(), lr=a.lr)
opt_d = torch.optim.Adam(disc.parameters(), lr=a.lr)
scaler_g = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
scaler_d = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
start, best, history = 0, -1.0, []

if a.resume:
    ck = torch.load(a.resume, map_location=dev, weights_only=False)
    ae.load_state_dict(ck["ae"]); disc.load_state_dict(ck["disc"])
    opt_g.load_state_dict(ck["opt_g"]); opt_d.load_state_dict(ck["opt_d"])
    start, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
    print(f"resumed from epoch {start}, best SSIM {best:.4f}")

ae_train = torch.nn.DataParallel(ae) if torch.cuda.device_count() > 1 else ae
dl = DataLoader(SeqCrops(train_ids, a.per_patient, a.crop, a.seed), batch_size=a.batch, shuffle=True,
                num_workers=a.workers, worker_init_fn=worker_init_fn, drop_last=True,
                pin_memory=True, persistent_workers=False)


def kl(mu, sig):
    return 0.5 * torch.mean(torch.sum(mu.pow(2) + sig.pow(2) - torch.log(sig.pow(2) + 1e-8) - 1, dim=[1, 2, 3, 4]))


def ssim3d(x, y, mask, data_range):
    """SSIM over a 3D volume with a 7^3 uniform window, averaged inside the brain mask."""
    k = torch.ones(1, 1, 7, 7, 7, device=x.device) / 343
    f = lambda t: torch.nn.functional.conv3d(t, k, padding=3)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mx, my = f(x), f(y)
    vx, vy, cxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))
    return float(s[mask].mean())


@torch.no_grad()
def validate():
    ae.eval(); ss, ps = [], []
    for sub in val_ids:
        img, lab = load_case(cache, sub)
        tumour = np.argwhere(lab > 0); c = tumour.mean(0).astype(int) if len(tumour) else np.array(img.shape[1:]) // 2
        img = pad_to(img, (a.crop,) * 3)
        c = np.clip(c + (np.array(img.shape[1:]) - np.array(lab.shape)) // 2, a.crop // 2, np.array(img.shape[1:]) - a.crop // 2)
        sl = tuple(slice(int(q) - a.crop // 2, int(q) + a.crop // 2) for q in c)
        for ch in range(4):
            x = torch.from_numpy(np.clip(img[ch][sl], *CLIP).astype(np.float32))[None, None].to(dev)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                r = ae.reconstruct(x)
            r = r.float(); m = x != 0
            if m.sum() == 0:
                continue
            rng_ = float(x[m].max() - x[m].min())
            ss.append(ssim3d(x, r, m, rng_))
            mse = float(((x - r)[m] ** 2).mean()); ps.append(10 * np.log10(rng_ ** 2 / max(mse, 1e-10)))
    ae.train(); release_memory()
    return float(np.mean(ss)), float(np.mean(ps))


def save(path, epoch):
    torch.save({"ae": ae.state_dict(), "disc": disc.state_dict(), "opt_g": opt_g.state_dict(),
                "opt_d": opt_d.state_dict(), "epoch": epoch, "best": best, "history": history,
                "config": vars(a), "clip": CLIP}, path)


print(f"device {dev} x{max(torch.cuda.device_count(), 1)} | train {len(train_ids)} x{a.per_patient} crops | "
      f"perceptual {'on' if perc else 'off'} | run {run}")
for epoch in range(start, a.epochs):
    te, lg, ld = time.time(), [], []
    use_adv = epoch >= a.adv_start
    for x in dl:
        x = x.to(dev, non_blocking=True)
        opt_g.zero_grad(set_to_none=True)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            r, mu, sig = ae_train(x)
            loss = torch.nn.functional.l1_loss(r, x) + 1e-6 * kl(mu, sig)
            if perc is not None:
                loss = loss + 0.3 * perc(r.float(), x.float())
            if use_adv:
                loss = loss + 0.01 * adv(disc(r.contiguous().float())[-1], target_is_real=True, for_discriminator=False)
        scaler_g.scale(loss).backward(); scaler_g.step(opt_g); scaler_g.update(); lg.append(loss.item())
        if use_adv:
            opt_d.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                d_loss = 0.5 * (adv(disc(r.detach().contiguous().float())[-1], target_is_real=False, for_discriminator=True)
                                + adv(disc(x.contiguous())[-1], target_is_real=True, for_discriminator=True))
            scaler_d.scale(d_loss).backward(); scaler_d.step(opt_d); scaler_d.update(); ld.append(d_loss.item())
    release_memory()
    rec = {"epoch": epoch, "g_loss": float(np.mean(lg)), "d_loss": float(np.mean(ld)) if ld else None,
           "epoch_min": round((time.time() - te) / 60, 2)}
    if (epoch + 1) % a.val_every == 0 or epoch == a.epochs - 1:
        s, ps = validate(); rec.update(val_ssim=s, val_psnr=ps)
        if s > best:
            best = s; save(f"{run}/best.pt", epoch)
        print(f"  val SSIM {s:.4f} | PSNR {ps:.2f} dB")
    history.append(rec); save(f"{run}/last.pt", epoch)
    json.dump(history, open(f"{run}/history.json", "w"), indent=1)
    print(f"epoch {epoch+1}/{a.epochs} g {rec['g_loss']:.4f} d {rec['d_loss']} {rec['epoch_min']} min | "
          f"best SSIM {best:.4f} | {(time.time()-t0)/3600:.2f} h")
    if (time.time() - t0) / 3600 > a.max_hours:
        print(f"time limit: resume with --resume {run}/last.pt"); break
print("done. best val SSIM:", round(best, 4), "(gate: >= 0.90)")
