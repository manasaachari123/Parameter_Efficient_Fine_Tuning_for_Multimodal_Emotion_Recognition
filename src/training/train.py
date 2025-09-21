import argparse, torch, torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import AutoTokenizer, AutoFeatureExtractor
import warnings
from sklearn.exceptions import UndefinedMetricWarning
from transformers import get_cosine_schedule_with_warmup
import math

# Suppress warnings from undefined metrics (e.g., F1 when class is missing)
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

# Dataset and model imports
from src.dataset.meld import MELDMultimodal
from src.models.multimodal import TriModalConcat, TriModalTAF, TriModalXTx

# ─── Reproducibility ─────────────────────────────────────────────
import random, numpy as np
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
torch.backends.cuda.matmul.allow_tf32 = True  # enable TF32 on CUDA-capable hardware

# -------- 1. Loss functions -------- 

mix_alpha = 0.5  # mixing weight for CombinedCELoss

class CombinedCELoss(nn.Module):
    """Combined standard CE and class-weighted CE."""
    def __init__(self, class_weights, alpha=0.5):
        super().__init__()
        self.alpha = alpha
        self.ce    = nn.CrossEntropyLoss()
        self.wce   = nn.CrossEntropyLoss(weight=class_weights)

    def forward(self, inputs, targets):
        loss_ce   = self.ce(inputs, targets)
        loss_wce  = self.wce(inputs, targets)
        return self.alpha * loss_ce + (1.0 - self.alpha) * loss_wce

class FocalLoss(nn.Module):
    """Focal loss for imbalanced classification."""
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce)
        focal = self.alpha[targets] * (1 - pt) ** self.gamma * ce
        if   self.reduction == 'mean': return focal.mean()
        elif self.reduction == 'sum' : return focal.sum()
        return focal

class HybridLoss(nn.Module):
    """λ·CE + (1-λ)·Focal"""
    def __init__(self, alpha, gamma=2, reduction='mean', ce_weight=0.1):
        super().__init__()
        self.focal = FocalLoss(alpha, gamma, reduction)
        self.ce    = nn.CrossEntropyLoss(reduction=reduction)
        self.lmbda = ce_weight

    def forward(self, logits, targets):
        return self.lmbda * self.ce(logits, targets) + \
               (1 - self.lmbda) * self.focal(logits, targets)

# ---------------------------------------------------------------- CLI
P = argparse.ArgumentParser()
P.add_argument("--index", default="/u/student/2023/cs23mtech11022/meld_peft/data/processed/meld_v1.jsonl")

# Modality toggles
P.add_argument("--no_text", action="store_true")
P.add_argument("--no_audio", action="store_true")
P.add_argument("--no_video", action="store_true")

# Router/XTx model flags
P.add_argument("--router", action="store_true")
P.add_argument("--xmodal", action="store_true", help="Enable Week-4 1-layer cross-modal Transformer")

# Per-modality encoder configuration
P.add_argument("--txt_mode", choices=["baseline","lora"], default="lora")
P.add_argument("--aud_mode", choices=["baseline","lora"], default="lora")
P.add_argument("--vid_mode", choices=["baseline","lora"], default="lora")

# Training parameters
P.add_argument("--bs", type=int, default=8)
P.add_argument("--accum", type=int, default=4)
P.add_argument("--lr", type=float, default=2e-4)
P.add_argument("--epochs", type=int, default=20)
P.add_argument("--patience", type=int, default=3)
args = P.parse_args()

# Determine active modalities
use_text  = not args.no_text
use_audio = not args.no_audio
use_video = not args.no_video

# Load tokenizers and feature extractors
tok = AutoTokenizer.from_pretrained("roberta-large") if use_text else None
fe  = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base") if use_audio else None

# Load dataset splits
train_set = MELDMultimodal(args.index, "train", use_text, use_audio, use_video)
dev_set   = MELDMultimodal(args.index, "dev",   use_text, use_audio, use_video)
test_set  = MELDMultimodal(args.index, "test",  use_text, use_audio, use_video)

# Define collate function for dynamic batching
collate = lambda b: MELDMultimodal.collate(b, tok, fe, use_text, use_audio, use_video)

# Create dataloaders
train_dl = DataLoader(train_set, batch_size=args.bs, shuffle=True, collate_fn=collate, num_workers=8, pin_memory=True)
dev_dl   = DataLoader(dev_set,   batch_size=args.bs, shuffle=False, collate_fn=collate, num_workers=8, pin_memory=True)
test_dl  = DataLoader(test_set,  batch_size=args.bs, shuffle=False, collate_fn=collate, num_workers=8, pin_memory=True)

# Load appropriate model based on flags
if args.xmodal:
    model = TriModalXTx(
        backbone_ckpt="/u/student/2023/cs23mtech11022/meld_peft/tri_samelora.pt",
        use_text=use_text, use_audio=use_audio, use_video=use_video)
elif args.router:
    model = TriModalTAF(
        backbone_ckpt="/u/student/2023/cs23mtech11022/meld_peft/tri_samelora.pt",
        use_text=use_text, use_audio=use_audio, use_video=use_video)
else:
    model = TriModalConcat(
        txt_mode=args.txt_mode, aud_mode=args.aud_mode, vid_mode=args.vid_mode,
        use_text=use_text, use_audio=use_audio, use_video=use_video)

# Send model to specified device
device = torch.device("cuda:4")
print(device)
model.to(device)

# Report total and trainable parameters
tot = sum(p.numel() for p in model.parameters())
trn = sum(p.numel() for p in model.parameters() if p.requires_grad)
lora = sum(p.numel() for n,p in model.named_parameters() if p.requires_grad and "lora_" in n)
head = sum(p.numel() for n,p in model.named_parameters() if p.requires_grad and "fusion" in n)
print(f"\nParams total {tot:,} | trainable {trn:,} (LoRA {lora:,}  fusion {head:,})")

xlo = sum(p.numel() for n,p in model.named_parameters() if p.requires_grad and "lora_" in n)
head = sum(p.numel() for n,p in model.named_parameters() if p.requires_grad and "classifier" in n)
print(f"... trainable {trn:,} (X-Tx LoRA {xlo:,}  head {head:,})")

# Pretty-print trainable parameters
trainables = []
total = 0
for name, p in model.named_parameters():
    if p.requires_grad:
        n = p.numel()
        trainables.append((name, n))
        total += n
print("TRAINABLE PARAMETERS")
for n, k in trainables:
    print(f"{n:55s} : {k:,}")
print(f"\nTotal trainable: {total:,}")

# Define optimizer based on model configuration
opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)

# Learning rate scheduler
total_steps = len(train_dl)//args.accum*args.epochs
scheduler = get_cosine_schedule_with_warmup(
    opt, num_warmup_steps=int(0.10*total_steps),
    num_training_steps=total_steps)

# Loss function and optional class weighting
class_weights = torch.tensor([0.6, 2.7, 7.0, 4.1, 1.9, 6.3, 2.5], device=device)
criterion = nn.CrossEntropyLoss()
# criterion = CombinedCELoss(class_weights=class_weights)
# criterion = FocalLoss(alpha=class_weights)
# criterion = HybridLoss(alpha=class_weights)

LAMB_KL = 0.00  # KL divergence weight (used with TAFRouter)

def kl_to_uniform(alpha):
    """KL(α || u) where u is uniform distribution over modalities."""
    m = alpha.numel()
    u = 1.0 / m
    return (alpha * (alpha.log() - math.log(u))).sum()

# ─────────────────────── Evaluation helper ─────────────────────────
@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval(); preds, gold = [], []
    for ids,mask,wav,wavmask,vid,y in loader:
        ids,mask,wav,wavmask,vid = [
            t.to(dev) if t is not None else None for t in (ids,mask,wav,wavmask,vid)
        ]
        logits = model(ids,mask,wav,wavmask,vid)
        preds.extend(logits.argmax(-1).cpu().tolist())
        gold.extend(y.tolist())
    acc = accuracy_score(gold, preds)
    f1  = f1_score(gold, preds, average="weighted")
    return acc, f1, preds, gold

# ─────────────────────── Training loop ───────────────────────────
best_f1, patience = 0.0, 0
for epoch in range(1, args.epochs+1):
    model.train(); opt.zero_grad()
    pbar = tqdm(train_dl, desc=f"epoch {epoch}")
    for step, batch in enumerate(pbar, 1):
        ids,mask,wav,wavmask,vid,y = [
            t.to(device) if t is not None else None for t in batch
        ]
        if args.router:
            logits, alpha = model(ids,mask,wav,wavmask,vid, return_alpha=True)
            ce_loss = criterion(logits, y.to(device))
            kl_loss = kl_to_uniform(alpha)
            loss = (ce_loss + LAMB_KL * kl_loss) / args.accum
        else:
            loss = criterion(model(ids,mask,wav,wavmask,vid), y.to(device)) / args.accum
        loss.backward()
        if step % args.accum == 0 or step == len(train_dl):
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            scheduler.step()
            opt.zero_grad()
            pbar.set_postfix({"loss": f"{loss.item()*args.accum:.3f}"})

    dev_acc, dev_f1, _, _ = evaluate(model, dev_dl, device)
    print(f"[epoch {epoch}] dev  Acc {dev_acc:.3f}  F1 {dev_f1:.3f}")
    if hasattr(model, "router"):
        print("α-weights:", model.router.weights().tolist())

    # Early stopping
    if dev_f1 > best_f1 + 1e-3:
        best_f1, patience = dev_f1, 0
        torch.save(model.state_dict(), "xmodal5.pt")
    else:
        patience += 1
        if patience >= args.patience:
            print("Early stop"); break

# ─────────────────────── Final Test Evaluation ───────────────────────
model.load_state_dict(torch.load("xmodal5.pt", map_location=device))
tst_acc, tst_f1, preds, gold = evaluate(model, test_dl, device)
print("\n=== FINAL TEST METRICS ===")
print(f"Accuracy  : {tst_acc:.3f}")
print(f"WeightedF1: {tst_f1:.3f}\n")
print(classification_report(gold, preds, target_names=list(MELDMultimodal.EMO.keys())))
if hasattr(model, "router"):
    print("α-weights:", model.router.weights().tolist())
