"""
Method 4: Masked Autoencoder (Transformer)
===========================================
Transformer encoder over temporal sequences of SBP bins within trials.
Dynamic masking re-randomized every epoch. Warmup + cosine LR.

Usage:
    python train.py --quick                     # sanity check
    python train.py --epochs 40 --wandb         # standard run
    python train.py --lr 3e-4 --dropout 0.15    # tuning
"""

import sys
import os
import argparse
import math
import time
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from data_utils import (
    DATA_DIR, N_CHANNELS, N_MASKED_CHANNELS,
    load_session, load_metadata, simulate_masking,
    compute_nmse_multi, get_validation_sessions, get_val_difficulty_labels,
    session_zscore_params, zscore_normalize, zscore_denormalize,
)

WANDB_PROJECT = "neuro-p2-phase1"

MAX_SEQ_LEN = 128
INPUT_DIM = N_CHANNELS + N_CHANNELS + 4  # 196


# ---------------------------------------------------------------------------
# Model (unchanged architecture — compatible with existing checkpoints)
# ---------------------------------------------------------------------------

class SinusoidalPE(nn.Module):
    def __init__(self, d_model, max_len=1024):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class MaskedAutoencoder(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, d_model=256, nhead=4,
                 num_layers=4, d_ff=512, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = SinusoidalPE(d_model, max_len=1024)
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_ff,
            dropout=dropout, activation='gelu', batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, N_CHANNELS),
        )

    def forward(self, x, padding_mask=None):
        h = self.input_proj(x)
        h = self.pos_enc(h)
        h = self.dropout(h)
        h = self.encoder(h, src_key_padding_mask=padding_mask)
        return self.output_head(h)


# ---------------------------------------------------------------------------
# Dataset — dynamic masking (re-randomized every epoch)
# ---------------------------------------------------------------------------

class DynamicTrialDataset(Dataset):
    def __init__(self, session_ids, data_dir, max_seq_len=MAX_SEQ_LEN,
                 n_masked_ch=N_MASKED_CHANNELS, seed=42):
        self.max_seq_len = max_seq_len
        self.n_masked_ch = n_masked_ch
        self.epoch_seed = seed

        self.trials = []
        for sid in session_ids:
            sess = load_session(data_dir, sid, is_test=False)
            sbp = sess['sbp']
            kin = sess['kinematics']
            mean, std = session_zscore_params(sbp)
            sbp_z = zscore_normalize(sbp, mean, std)

            for ti in range(sess['n_trials']):
                s, e = int(sess['start_bins'][ti]), int(sess['end_bins'][ti])
                if e - s < 5:
                    continue
                self.trials.append((
                    sbp_z[s:e].astype(np.float32),
                    kin[s:e].astype(np.float32),
                    e - s,
                ))

    def set_epoch(self, epoch):
        self.epoch_seed = epoch * 1000 + 42

    def __len__(self):
        return len(self.trials)

    def __getitem__(self, idx):
        sbp, kin, tlen = self.trials[idx]
        T = self.max_seq_len
        rng = np.random.RandomState(self.epoch_seed + idx)

        if tlen > T:
            off = rng.randint(0, tlen - T)
            sbp, kin = sbp[off:off+T], kin[off:off+T]
            sl = T
        else:
            sl = tlen

        mind = np.zeros((sl, N_CHANNELS), dtype=np.float32)
        for t in range(sl):
            ch = rng.choice(N_CHANNELS, size=self.n_masked_ch, replace=False)
            mind[t, ch] = 1.0

        sbp_in = sbp[:sl].copy()
        sbp_in[mind.astype(bool)] = 0.0
        target = sbp[:sl].copy()

        def pad(a):
            if a.shape[0] >= T:
                return a[:T]
            return np.pad(a, [(0, T - a.shape[0])] + [(0, 0)] * (a.ndim - 1))

        feat = pad(np.concatenate([sbp_in, mind, kin[:sl]], axis=1))
        target, mind = pad(target), pad(mind)
        pmask = np.ones(T, dtype=bool)
        pmask[:sl] = False
        return (torch.from_numpy(feat), torch.from_numpy(target),
                torch.from_numpy(mind), torch.from_numpy(pmask))


# ---------------------------------------------------------------------------
# Scheduler — warmup + cosine
# ---------------------------------------------------------------------------

def make_scheduler(optimizer, warmup, total, min_ratio=0.01):
    def lr_fn(ep):
        if ep < warmup:
            return (ep + 1) / warmup
        p = (ep - warmup) / max(total - warmup, 1)
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1 + math.cos(math.pi * p))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_epoch(model, loader, optimizer, device, recon_weight=0.0):
    model.train()
    total_loss = 0
    n = 0
    for feat, tgt, tmask, pmask in loader:
        feat, tgt = feat.to(device), tgt.to(device)
        tmask, pmask = tmask.to(device), pmask.to(device)

        pred = model(feat, padding_mask=pmask)
        diff2 = (pred - tgt) ** 2

        masked_loss = (diff2 * tmask).sum() / tmask.sum().clamp(min=1)
        if recon_weight > 0:
            valid = (~pmask).unsqueeze(-1).float()
            recon_loss = (diff2 * valid).sum() / valid.sum().clamp(min=1)
            loss = masked_loss + recon_weight * recon_loss
        else:
            loss = masked_loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += masked_loss.item()
        n += 1
    return total_loss / max(n, 1)


def validate_model(model, val_ids, data_dir, device, max_seq_len=MAX_SEQ_LEN):
    model.eval()
    results = []
    with torch.no_grad():
        for sid in val_ids:
            sess = load_session(data_dir, sid, is_test=False)
            sbp = sess['sbp']
            kin = sess['kinematics']
            mean, std = session_zscore_params(sbp)
            sbp_z = zscore_normalize(sbp, mean, std)
            sim_mask = simulate_masking(sbp, sess['start_bins'], sess['end_bins'],
                                        sess['n_trials'], seed=42)
            sbp_mz = sbp_z.copy()
            sbp_mz[sim_mask] = 0.0
            pred_z = sbp_z.copy()

            for ti in range(sess['n_trials']):
                s, e = int(sess['start_bins'][ti]), int(sess['end_bins'][ti])
                tmask = sim_mask[s:e]
                if not tmask.any():
                    continue
                tlen = e - s
                mind = tmask.astype(np.float32)

                for cs in range(0, tlen, max_seq_len):
                    ce = min(cs + max_seq_len, tlen)
                    cl = ce - cs
                    f = np.concatenate([sbp_mz[s+cs:s+ce], mind[cs:ce],
                                        kin[s+cs:s+ce]], axis=1).astype(np.float32)
                    T = max_seq_len
                    if cl < T:
                        f = np.pad(f, ((0, T - cl), (0, 0)))
                    ft = torch.from_numpy(f).unsqueeze(0).to(device)
                    pm = torch.ones(1, T, dtype=torch.bool, device=device)
                    pm[0, :cl] = False
                    out = model(ft, padding_mask=pm).cpu().numpy()[0, :cl]
                    for lt in range(cl):
                        t = s + cs + lt
                        mc = np.where(sim_mask[t])[0]
                        if len(mc):
                            pred_z[t, mc] = out[lt, mc]

            pred = zscore_denormalize(pred_z, mean, std)
            results.append((sbp, pred, sim_mask, sid))
    return compute_nmse_multi(results)


def main():
    pa = argparse.ArgumentParser(description='Masked Autoencoder training')
    pa.add_argument('--data-dir', type=str, default=DATA_DIR)
    pa.add_argument('--epochs', type=int, default=40)
    pa.add_argument('--batch-size', type=int, default=64)
    pa.add_argument('--lr', type=float, default=5e-4)
    pa.add_argument('--warmup-epochs', type=int, default=5)
    pa.add_argument('--dropout', type=float, default=0.1)
    pa.add_argument('--recon-weight', type=float, default=0.0,
                    help='Auxiliary reconstruction loss on all channels')
    pa.add_argument('--d-model', type=int, default=256)
    pa.add_argument('--nhead', type=int, default=4)
    pa.add_argument('--num-layers', type=int, default=4)
    pa.add_argument('--d-ff', type=int, default=512)
    pa.add_argument('--max-seq-len', type=int, default=MAX_SEQ_LEN)
    pa.add_argument('--save-every', type=int, default=10)
    pa.add_argument('--quick', action='store_true')
    pa.add_argument('--wandb', action='store_true')
    pa.add_argument('--wandb-project', type=str, default=WANDB_PROJECT)
    pa.add_argument('--wandb-name', type=str, default=None)
    args = pa.parse_args()

    use_wandb = args.wandb
    if use_wandb:
        import wandb
        name = args.wandb_name or (
            f"mae_lr{args.lr}_do{args.dropout}_ep{args.epochs}_rw{args.recon_weight}"
        )
        wandb.init(project=args.wandb_project, name=name, config=vars(args))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    train_ids, val_ids = get_validation_sessions(args.data_dir)
    if args.quick:
        train_ids, val_ids = train_ids[:5], val_ids[:3]
        args.epochs = 2

    print(f"Train: {len(train_ids)}, Val: {len(val_ids)}")
    print(f"Epochs: {args.epochs}  BS: {args.batch_size}  LR: {args.lr}  "
          f"Dropout: {args.dropout}  Warmup: {args.warmup_epochs}  "
          f"recon_w: {args.recon_weight}")

    print("Building dataset...")
    t0 = time.time()
    ds = DynamicTrialDataset(train_ids, args.data_dir,
                             max_seq_len=args.max_seq_len)
    print(f"  {len(ds)} trials ({time.time()-t0:.1f}s)")

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=4, pin_memory=True, drop_last=True)

    model = MaskedAutoencoder(
        d_model=args.d_model, nhead=args.nhead,
        num_layers=args.num_layers, d_ff=args.d_ff, dropout=args.dropout,
    ).to(device)
    npar = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params: {npar:,}")

    if use_wandb:
        wandb.config.update({"n_params": npar, "n_examples": len(ds)})

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = make_scheduler(opt, args.warmup_epochs, args.epochs)

    def save_ckpt(path, ep, vnmse, best):
        torch.save({'epoch': ep, 'model_state_dict': model.state_dict(),
                     'optimizer_state_dict': opt.state_dict(),
                     'scheduler_state_dict': sched.state_dict(),
                     'val_nmse': vnmse, 'best_nmse': best}, path)

    best = float('inf')
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        ds.set_epoch(ep)
        loss = train_epoch(model, loader, opt, device,
                           recon_weight=args.recon_weight)
        sched.step()
        vnmse = validate_model(model, val_ids[:3], args.data_dir, device,
                               max_seq_len=args.max_seq_len)
        dt = time.time() - t0
        is_best = vnmse < best
        if is_best:
            best = vnmse
            save_ckpt('best_model.pt', ep, vnmse, best)
        if args.save_every and ep % args.save_every == 0:
            save_ckpt(f'checkpoint_epoch{ep}.pt', ep, vnmse, best)
        save_ckpt('last_model.pt', ep, vnmse, best)

        lr_now = opt.param_groups[0]['lr']
        print(f"Ep {ep:3d}/{args.epochs} | loss={loss:.4f} | "
              f"val={vnmse:.4f} {'*' if is_best else ''} | "
              f"lr={lr_now:.2e} | {dt:.0f}s")
        if use_wandb:
            wandb.log({"epoch": ep, "train/loss": loss, "val/nmse": vnmse,
                        "val/best": best, "lr": lr_now, "time_s": dt})

    print("\nFull validation with best model...")
    ckpt = torch.load('best_model.pt', weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    full = validate_model(model, val_ids, args.data_dir, device,
                          max_seq_len=args.max_seq_len)
    print(f"Full val NMSE: {full:.4f} (best epoch {ckpt['epoch']})")

    cfg = {k: getattr(args, k) for k in
           ['d_model', 'nhead', 'num_layers', 'd_ff', 'max_seq_len',
            'dropout', 'recon_weight', 'warmup_epochs',
            'epochs', 'batch_size', 'lr']}
    cfg.update({'best_val_nmse': best, 'best_epoch': ckpt['epoch'],
                'full_val_nmse': full})
    with open('config.json', 'w') as f:
        json.dump(cfg, f, indent=2)
    print("Saved config.json, best_model.pt, last_model.pt")

    if use_wandb:
        wandb.summary.update({"nmse/best_val": best, "nmse/full_val": full,
                              "best_epoch": ckpt['epoch']})
        wandb.finish()


if __name__ == '__main__':
    main()
