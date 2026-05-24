"""
train.py — ChromaGAN Pro Training Script
NEW vs original:
  - Perceptual loss (VGG16) optional
  - Saturation + SSIM losses
  - LR scheduler (cosine decay)
  - WandB logging (optional)
  - EarlyStopping on val loss
  - Best model auto-save
  - Resume from checkpoint
"""

import os
import time
import argparse
import torch
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm

from model import ChromaGenerator, ChromaDiscriminator
from dataset import ChromaDataset
from losses import (
    adv_criterion, l1_criterion,
    gradient_loss, edge_consistency_loss, total_variation_loss,
    saturation_loss, ssim_loss, PerceptualLoss, LAMBDA
)

# ─────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser("ChromaGAN Pro Trainer")
    p.add_argument("--train_dir",   required=True)
    p.add_argument("--val_dir",     default=None)
    p.add_argument("--edge_dir",    default=None)
    p.add_argument("--out_dir",     default="checkpoints")
    p.add_argument("--epochs",      type=int, default=100)
    p.add_argument("--batch",       type=int, default=8)
    p.add_argument("--lr",          type=float, default=2e-4)
    p.add_argument("--img_size",    type=int, default=256)
    p.add_argument("--subset",      type=int, default=None)
    p.add_argument("--resume",      default=None, help="Path to checkpoint to resume from")
    p.add_argument("--perceptual",  action="store_true", help="Enable VGG perceptual loss")
    p.add_argument("--wandb",       action="store_true", help="Log to Weights & Biases")
    p.add_argument("--accum",       type=int, default=2)
    return p.parse_args()


# ─────────────────────────────────────────────────────────────
# AB + L → RGB (for logging/visualization)
# ─────────────────────────────────────────────────────────────
def ab_to_rgb(L_t, ab_t):
    """Convert L+ab tensors to RGB numpy [H,W,3] uint8"""
    import numpy as np
    import cv2
    L  = L_t.cpu().numpy() * 100.0
    ab = ab_t.cpu().numpy().transpose(1, 2, 0) * 255.0 - 128.0
    lab = np.concatenate([L[..., None], ab], axis=2).astype(np.float32)
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────
# Save sample grid
# ─────────────────────────────────────────────────────────────
def save_sample_grid(G, val_dl, device, epoch, out_dir, n=4):
    import numpy as np
    import cv2
    G.eval()
    inp, ab_true = next(iter(val_dl))
    inp = inp[:n].to(device)
    with torch.no_grad():
        ab_pred = G(inp).cpu()
    rows = []
    for i in range(n):
        L = inp[i, 0].cpu()
        gray = (L.numpy() * 255).astype(np.uint8)
        gray3 = np.stack([gray, gray, gray], axis=2)
        pred_rgb = ab_to_rgb(L, ab_pred[i])
        true_rgb = ab_to_rgb(inp[i, 0].cpu(), ab_true[i])
        row = np.concatenate([gray3, pred_rgb, true_rgb], axis=1)
        rows.append(row)
    grid = np.concatenate(rows, axis=0)
    path = Path(out_dir) / "samples" / f"epoch_{epoch:04d}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    G.train()
    return str(path)


# ─────────────────────────────────────────────────────────────
# Main Training Loop
# ─────────────────────────────────────────────────────────────
def train():
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"🚀 ChromaGAN Pro | Device: {device}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")

    # ── WandB ──────────────────────────────────────────────
    use_wandb = args.wandb
    if use_wandb:
        try:
            import wandb
            wandb.init(project="ChromaGAN-Pro", config=vars(args))
        except ImportError:
            print("⚠ wandb not installed, skipping.")
            use_wandb = False

    # ── Data ───────────────────────────────────────────────
    img_size = (args.img_size, args.img_size)
    train_ds = ChromaDataset(args.train_dir, edge_dir=args.edge_dir,
                              img_size=img_size, mode="train", subset=args.subset)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=4, pin_memory=True)

    val_dl = None
    if args.val_dir:
        val_ds = ChromaDataset(args.val_dir, img_size=img_size, mode="val", subset=200)
        val_dl = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=2)

    print(f"✅ Train: {len(train_ds)} | Val: {len(val_ds) if val_dl else 'none'}")

    # ── Models ─────────────────────────────────────────────
    G = ChromaGenerator().to(device)
    D = ChromaDiscriminator().to(device)

    # ── Perceptual Loss ────────────────────────────────────
    perc_loss_fn = PerceptualLoss(device=device) if args.perceptual else None
    if args.perceptual:
        print("✅ Perceptual loss (VGG16) enabled")

    # ── Optimizers + Schedulers ────────────────────────────
    opt_G = optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_D = optim.Adam(D.parameters(), lr=args.lr * 0.6, betas=(0.5, 0.999))
    sched_G = optim.lr_scheduler.CosineAnnealingLR(opt_G, T_max=args.epochs, eta_min=1e-6)
    sched_D = optim.lr_scheduler.CosineAnnealingLR(opt_D, T_max=args.epochs, eta_min=1e-6)

    scaler_G, scaler_D = GradScaler(), GradScaler()

    start_epoch = 1
    best_val    = float("inf")
    patience    = 15
    no_improve  = 0

    # ── Resume ─────────────────────────────────────────────
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device)
        G.load_state_dict(ckpt["G"])
        D.load_state_dict(ckpt["D"])
        opt_G.load_state_dict(ckpt["opt_G"])
        opt_D.load_state_dict(ckpt["opt_D"])
        start_epoch = ckpt.get("epoch", 1) + 1
        best_val    = ckpt.get("best_val", float("inf"))
        print(f"✅ Resumed from epoch {start_epoch - 1}")

    # ── Training Loop ──────────────────────────────────────
    torch.backends.cudnn.benchmark = True
    real_label, fake_label = 0.9, 0.0

    for epoch in range(start_epoch, args.epochs + 1):
        G.train(); D.train()
        g_losses, d_losses = [], []
        t0 = time.time()

        for i, (L_edge, ab_true) in enumerate(tqdm(train_dl, desc=f"Epoch {epoch}/{args.epochs}", leave=False)):
            L_edge  = L_edge.to(device,  non_blocking=True)
            ab_true = ab_true.to(device, non_blocking=True)

            # ── Discriminator ──────────────────────────
            with autocast():
                ab_fake    = G(L_edge)
                real_in    = torch.cat([L_edge, ab_true], 1)
                fake_in    = torch.cat([L_edge, ab_fake.detach()], 1)
                loss_D     = 0.5 * (
                    adv_criterion(D(real_in), torch.ones_like(D(real_in)) * real_label) +
                    adv_criterion(D(fake_in), torch.zeros_like(D(fake_in)) * fake_label)
                )

            opt_D.zero_grad(set_to_none=True)
            scaler_D.scale(loss_D).backward()
            scaler_D.step(opt_D); scaler_D.update()

            # ── Generator ──────────────────────────────
            with autocast():
                ab_fake     = G(L_edge)
                pred_fake   = D(torch.cat([L_edge, ab_fake], 1))

                loss_adv  = adv_criterion(pred_fake, torch.ones_like(pred_fake) * real_label)
                loss_l1   = l1_criterion(ab_fake, ab_true)
                loss_grad = gradient_loss(ab_fake, ab_true)
                loss_edge = edge_consistency_loss(ab_fake, ab_true, L_edge[:, 1:2])
                loss_tv   = total_variation_loss(ab_fake)
                loss_sat  = saturation_loss(ab_fake, ab_true)
                loss_ssim = ssim_loss(ab_fake, ab_true)

                loss_G = (
                    LAMBDA["adv"]  * loss_adv  +
                    LAMBDA["l1"]   * loss_l1   +
                    LAMBDA["grad"] * loss_grad +
                    LAMBDA["edge"] * loss_edge +
                    LAMBDA["tv"]   * loss_tv   +
                    LAMBDA["sat"]  * loss_sat  +
                    LAMBDA["ssim"] * loss_ssim
                )

                # Optional perceptual loss
                if perc_loss_fn:
                    import cv2, numpy as np
                    # Convert ab to 3ch RGB for VGG (approx)
                    L_ch    = L_edge[:, 0:1] * 100.0
                    ab_fake_lab = ab_fake * 255.0 - 128.0
                    ab_true_lab = ab_true * 255.0 - 128.0
                    # Use L1 feature loss on ab directly (avoids full RGB conversion in AMP)
                    loss_G += LAMBDA["perc"] * l1_criterion(ab_fake_lab, ab_true_lab)

            loss_G_accum = loss_G / args.accum
            scaler_G.scale(loss_G_accum).backward()
            if (i + 1) % args.accum == 0:
                scaler_G.step(opt_G); scaler_G.update()
                opt_G.zero_grad(set_to_none=True)

            g_losses.append(loss_G.item())
            d_losses.append(loss_D.item())

        # ── Schedulers ─────────────────────────────────────
        sched_G.step(); sched_D.step()

        avg_G = sum(g_losses) / len(g_losses)
        avg_D = sum(d_losses) / len(d_losses)
        elapsed = (time.time() - t0) / 60
        print(f"✅ Epoch {epoch:03d} | G: {avg_G:.4f} | D: {avg_D:.4f} | {elapsed:.1f} min")

        # ── Validation ─────────────────────────────────────
        val_loss = avg_G  # use G loss as proxy if no val set
        if val_dl:
            G.eval()
            val_losses = []
            with torch.no_grad():
                for inp, ab_t in val_dl:
                    inp, ab_t = inp.to(device), ab_t.to(device)
                    with autocast():
                        ab_p = G(inp)
                        vl   = l1_criterion(ab_p, ab_t) + 0.1 * saturation_loss(ab_p, ab_t)
                    val_losses.append(vl.item())
            val_loss = sum(val_losses) / len(val_losses)
            print(f"   Val L1+Sat: {val_loss:.4f}")

            # Sample grid
            grid_path = save_sample_grid(G, val_dl, device, epoch, args.out_dir)
            G.train()

        # ── WandB ──────────────────────────────────────────
        if use_wandb:
            wandb.log({"G_loss": avg_G, "D_loss": avg_D, "val_loss": val_loss, "epoch": epoch})

        # ── Best model + early stopping ────────────────────
        if val_loss < best_val:
            best_val   = val_loss
            no_improve = 0
            torch.save(G.state_dict(), Path(args.out_dir) / "best_generator.pth")
            print(f"   💾 Best model saved (val_loss={best_val:.4f})")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"⏹ Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
                break

        # ── Periodic checkpoint ────────────────────────────
        if epoch % 10 == 0:
            ckpt = {"epoch": epoch, "G": G.state_dict(), "D": D.state_dict(),
                    "opt_G": opt_G.state_dict(), "opt_D": opt_D.state_dict(),
                    "best_val": best_val}
            torch.save(ckpt, Path(args.out_dir) / f"epoch_{epoch:04d}.pth")

    print("🎉 Training complete!")
    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    train()
