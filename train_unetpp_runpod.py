"""
RunPod A40 training script for UNet++ EfficientNet-B4 on Severstal Steel Defect dataset.
Optimized for NVIDIA A40 (48GB VRAM) with comprehensive validation metrics.

Setup on RunPod:
1. Launch a pod with PyTorch template (select A40 GPU)
2. Upload dataset to /workspace/data/
   - /workspace/data/train.csv
   - /workspace/data/train_images/
3. Install dependencies:
   pip install segmentation-models-pytorch torchmetrics pandas scikit-learn tqdm matplotlib
4. Run training:
   python train_unetpp_runpod.py
"""

import os
import csv
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.v2 as T
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import segmentation_models_pytorch as smp
import torchmetrics

# ========================== CONFIG ==========================
RUNPOD_DATA = "/workspace/data"

CFG = {
    "TRAIN_CSV": os.path.join(RUNPOD_DATA, "train.csv"),
    "TRAIN_IMAGES": os.path.join(RUNPOD_DATA, "train_images"),
    "SAVE_DIR": "/workspace/checkpoints",
    "LOG_CSV": "/workspace/checkpoints/training_log.csv",
    "ENCODER": "efficientnet-b4",
    "ENCODER_WEIGHTS": "imagenet",
    "NUM_CLASSES": 4,
    "CLASS_NAMES": ["scratch", "dent", "patch_minor", "patch_major"],
    "HEIGHT": 256,
    "WIDTH": 1600,
    "BATCH_SIZE": 16,               # A40 48GB can handle larger batches
    "ACCUM_STEPS": 2,               # Gradient accumulation → effective batch = 32
    "NUM_WORKERS": 8,               # RunPod pods typically have 8+ vCPUs
    "EPOCHS": 36,
    "LR": 3e-4,
    "ENCODER_LR_MULT": 0.1,        # Encoder trains at 10% of decoder LR
    "WARMUP_EPOCHS": 2,
    "WEIGHT_DECAY": 1e-4,
    "GRAD_CLIP": 1.0,
    "DICE_WEIGHT": 0.5,
    "FOCAL_WEIGHT": 0.5,
    "VAL_SPLIT": 0.2,
    "SEED": 42,
    "INCLUDE_NEGATIVES": False,
    "NEGATIVE_RATIO": 0.3,
    "USE_AMP": True,                # Mixed precision — ~2x faster, half memory
    "USE_TTA": True,
    "THRESHOLD": 0.5,
    "SAVE_EVERY": 5,                # Save periodic checkpoint every N epochs
    "PATIENCE": 6,                  # Early stop if val dice doesn't improve for N epochs (0 = disabled)
    "MIN_DELTA": 1e-4,              # Min mean-dice gain to count as improvement
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ========================== RLE DECODE ==========================
def rle_decode(mask_rle, shape=(1600, 256)):
    if pd.isna(mask_rle):
        return np.zeros(shape, dtype=np.uint8)
    s = mask_rle.split()
    starts, lengths = [np.asarray(x, dtype=int) for x in (s[0:][::2], s[1:][::2])]
    ends = starts + lengths
    img = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        img[lo:hi] = 1
    return img.reshape(shape).T


# ========================== LOSSES ==========================
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1 - probs) * (1 - targets)
        focal_weight = (1 - pt) ** self.gamma
        loss = focal_weight * bce
        if self.alpha is not None:
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            loss = alpha_t * loss
        return loss.mean()


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        intersection = (probs * targets).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    def __init__(self, dice_weight=0.5, focal_weight=0.5, focal_gamma=2.0, focal_alpha=None):
        super().__init__()
        self.dice_loss = DiceLoss()
        self.focal_loss = FocalLoss(gamma=focal_gamma, alpha=focal_alpha)
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight

    def forward(self, logits, targets):
        return self.dice_weight * self.dice_loss(logits, targets) + \
               self.focal_weight * self.focal_loss(logits, targets)


# ========================== DATASET ==========================
class SeverstalSegDataset(Dataset):
    def __init__(self, image_ids, df, image_dir, transform=None):
        self.image_ids = image_ids
        self.image_dir = image_dir
        self.transform = transform
        # Precompute lookup: {ImageId -> [(ClassId, EncodedPixels), ...]}
        self.annotations = {}
        for _, row in df.iterrows():
            img_id = row["ImageId"]
            if img_id not in self.annotations:
                self.annotations[img_id] = []
            self.annotations[img_id].append((int(row["ClassId"]), row["EncodedPixels"]))

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        img_path = os.path.join(self.image_dir, img_id)
        img = Image.open(img_path).convert("RGB")

        mask = np.zeros((CFG["HEIGHT"], CFG["WIDTH"], CFG["NUM_CLASSES"]), dtype=np.uint8)
        if img_id in self.annotations:
            for cls_id, rle in self.annotations[img_id]:
                mask[:, :, cls_id - 1] = rle_decode(rle)

        if self.transform:
            img = self.transform(img)
        else:
            img = T.Compose([
                T.ToImage(),
                T.Resize((CFG["HEIGHT"], CFG["WIDTH"]), antialias=True),
                T.ToDtype(torch.float32, scale=True),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])(img)

        mask = torch.from_numpy(mask).permute(2, 0, 1).float()
        return img, mask


# ========================== TRANSFORMS ==========================
def get_train_transform():
    return T.Compose([
        T.ToImage(),
        T.Resize((CFG["HEIGHT"], CFG["WIDTH"]), antialias=True),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.1, contrast=0.1),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_val_transform():
    return T.Compose([
        T.ToImage(),
        T.Resize((CFG["HEIGHT"], CFG["WIDTH"]), antialias=True),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


# ========================== METRICS (torchmetrics) ==========================
def create_metrics(num_classes, device):
    """Create per-class torchmetrics metric objects."""
    metrics = {}
    for c in range(num_classes):
        metrics[c] = {
            "precision": torchmetrics.Precision(task="binary").to(device),
            "recall": torchmetrics.Recall(task="binary").to(device),
            "accuracy": torchmetrics.Accuracy(task="binary").to(device),
            "f1": torchmetrics.F1Score(task="binary").to(device),
            "iou": torchmetrics.JaccardIndex(task="binary").to(device),
        }
    return metrics


def update_metrics(metrics, logits, targets, threshold=0.5):
    """Update all metric objects with a batch of predictions."""
    preds = (torch.sigmoid(logits) > threshold).int()
    targets_int = targets.int()
    for c in range(len(metrics)):
        p = preds[:, c].flatten()
        t = targets_int[:, c].flatten()
        for metric in metrics[c].values():
            metric.update(p, t)


def compute_metrics(metrics):
    """Compute all metrics and return as dict of arrays."""
    num_classes = len(metrics)
    metric_names = list(metrics[0].keys())
    results = {}
    for name in metric_names:
        values = []
        for c in range(num_classes):
            values.append(metrics[c][name].compute().item())
        results[name] = np.array(values)
    return results


def reset_metrics(metrics):
    """Reset all metric objects for next epoch."""
    for c in metrics:
        for metric in metrics[c].values():
            metric.reset()


# ========================== CSV LOGGER ==========================
class CSVLogger:
    def __init__(self, filepath, fieldnames):
        self.filepath = filepath
        self.fieldnames = fieldnames
        with open(filepath, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

    def log(self, row_dict):
        with open(self.filepath, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(row_dict)


# ========================== TRAINING ==========================
def train_one_epoch(model, loader, optimizer, criterion, scaler, epoch, total_epochs):
    model.train()
    total_loss = 0.0
    accum_steps = CFG["ACCUM_STEPS"]
    optimizer.zero_grad()

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Train]", leave=False)
    for i, (images, masks) in enumerate(pbar):
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        with torch.amp.autocast(device_type="cuda", enabled=CFG["USE_AMP"]):
            logits = model(images)
            loss = criterion(logits, masks) / accum_steps

        scaler.scale(loss).backward()

        if (i + 1) % accum_steps == 0 or (i + 1) == len(loader):
            if CFG["GRAD_CLIP"] > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["GRAD_CLIP"])
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        total_loss += loss.item() * accum_steps * images.size(0)
        pbar.set_postfix(loss=f"{loss.item() * accum_steps:.4f}")

    return total_loss / len(loader.dataset)


# ========================== VALIDATION ==========================
@torch.no_grad()
def validate(model, loader, criterion, metrics):
    model.eval()
    total_loss = 0.0
    reset_metrics(metrics)

    pbar = tqdm(loader, desc="Validating", leave=False)
    for images, masks in pbar:
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        with torch.amp.autocast(device_type="cuda", enabled=CFG["USE_AMP"]):
            logits = model(images)
            loss = criterion(logits, masks)

        total_loss += loss.item() * images.size(0)
        update_metrics(metrics, logits.float(), masks)
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    results = compute_metrics(metrics)
    results["val_loss"] = total_loss / len(loader.dataset)
    return results


# ========================== MAIN ==========================
def main():
    print("=" * 66)
    print("UNet++ EfficientNet-B4 — RunPod A40 Training")
    print("=" * 66)
    print(f"Device: {DEVICE}")
    print(f"GPUs: {torch.cuda.device_count()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB")
    print(f"AMP: {CFG['USE_AMP']}")
    print(f"Batch size: {CFG['BATCH_SIZE']} x {CFG['ACCUM_STEPS']} = {CFG['BATCH_SIZE'] * CFG['ACCUM_STEPS']} effective")
    print(f"Workers: {CFG['NUM_WORKERS']}")

    os.makedirs(CFG["SAVE_DIR"], exist_ok=True)

    # Load CSV
    df = pd.read_csv(CFG["TRAIN_CSV"])
    defect_image_ids = list(df["ImageId"].unique())
    print(f"Images with defects: {len(defect_image_ids)}")

    all_image_ids = defect_image_ids
    print(f"Total training pool: {len(all_image_ids)}")

    # Train/val split
    train_ids, val_ids = train_test_split(
        all_image_ids, test_size=CFG["VAL_SPLIT"], random_state=CFG["SEED"]
    )
    print(f"Train: {len(train_ids)}, Val: {len(val_ids)}")

    # Datasets
    train_ds = SeverstalSegDataset(train_ids, df, CFG["TRAIN_IMAGES"], transform=get_train_transform())
    val_ds = SeverstalSegDataset(val_ids, df, CFG["TRAIN_IMAGES"], transform=get_val_transform())

    train_loader = DataLoader(
        train_ds, batch_size=CFG["BATCH_SIZE"], shuffle=True,
        num_workers=CFG["NUM_WORKERS"], pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=CFG["BATCH_SIZE"], shuffle=False,
        num_workers=CFG["NUM_WORKERS"], pin_memory=True,
    )

    # Model: UNet++ with EfficientNet-B4 + SCSE attention
    model = smp.UnetPlusPlus(
        encoder_name=CFG["ENCODER"],
        encoder_weights=CFG["ENCODER_WEIGHTS"],
        in_channels=3,
        classes=CFG["NUM_CLASSES"],
        decoder_attention_type="scse",
    )
    model.to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    # Differential learning rate: encoder slower, decoder faster
    encoder_params = list(model.encoder.parameters())
    decoder_params = list(model.decoder.parameters()) + list(model.segmentation_head.parameters())

    optimizer = torch.optim.AdamW([
        {"params": encoder_params, "lr": CFG["LR"] * CFG["ENCODER_LR_MULT"]},
        {"params": decoder_params, "lr": CFG["LR"]},
    ], weight_decay=CFG["WEIGHT_DECAY"])

    # Cosine annealing with warm restarts
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=CFG["EPOCHS"], T_mult=1, eta_min=1e-6
    )

    # Combined Dice + Focal Loss
    alpha = torch.tensor([0.4, 0.6, 0.15, 0.4]).reshape(1, 4, 1, 1).to(DEVICE)
    criterion = CombinedLoss(
        dice_weight=CFG["DICE_WEIGHT"],
        focal_weight=CFG["FOCAL_WEIGHT"],
        focal_gamma=2.0,
        focal_alpha=alpha,
    )
    print(f"Loss: Dice({CFG['DICE_WEIGHT']}) + Focal({CFG['FOCAL_WEIGHT']}, gamma=2.0)")

    # AMP scaler
    scaler = torch.amp.GradScaler(enabled=CFG["USE_AMP"])

    # Torchmetrics
    metrics = create_metrics(CFG["NUM_CLASSES"], DEVICE)

    # CSV Logger
    class_names = CFG["CLASS_NAMES"]
    metric_names = ["f1", "iou", "precision", "recall", "accuracy"]
    csv_fields = ["epoch", "train_loss", "val_loss"]
    for m in metric_names:
        csv_fields.append(f"{m}_macro")
    for m in metric_names:
        for cn in class_names:
            csv_fields.append(f"{m}_{cn}")
    csv_fields += ["enc_lr", "dec_lr", "epoch_time_s"]
    logger = CSVLogger(CFG["LOG_CSV"], csv_fields)

    print(f"CSV log: {CFG['LOG_CSV']}")
    print("=" * 66)
    print()

    # Training loop
    best_dice = 0.0
    epochs_no_improve = 0

    for epoch in range(1, CFG["EPOCHS"] + 1):
        t0 = time.time()

        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler, epoch, CFG["EPOCHS"]
        )
        results = validate(model, val_loader, criterion, metrics)
        scheduler.step()

        epoch_time = time.time() - t0
        val_loss = results["val_loss"]
        enc_lr = optimizer.param_groups[0]["lr"]
        dec_lr = optimizer.param_groups[1]["lr"]

        dice = results["f1"]
        iou = results["iou"]
        prec = results["precision"]
        rec = results["recall"]
        acc = results["accuracy"]
        mean_dice = dice.mean()

        # Print detailed epoch summary
        print(f"\nEpoch {epoch}/{CFG['EPOCHS']} ({epoch_time:.0f}s)")
        print(f"  Train Loss: {train_loss:.4f}  |  Val Loss: {val_loss:.4f}")
        print(f"  LR (enc/dec): {enc_lr:.6f} / {dec_lr:.6f}")
        print(f"  {'Class':<14} {'Dice':>7} {'IoU':>7} {'Prec':>7} {'Recall':>7} {'Acc':>7}")
        print(f"  {'-'*14} {'-'*7} {'-'*7} {'-'*7} {'-'*7} {'-'*7}")
        for c in range(CFG["NUM_CLASSES"]):
            print(
                f"  {class_names[c]:<14} "
                f"{dice[c]*100:>6.1f}% {iou[c]*100:>6.1f}% "
                f"{prec[c]*100:>6.1f}% {rec[c]*100:>6.1f}% {acc[c]*100:>6.1f}%"
            )
        print(
            f"  {'MACRO':<14} "
            f"{dice.mean()*100:>6.1f}% {iou.mean()*100:>6.1f}% "
            f"{prec.mean()*100:>6.1f}% {rec.mean()*100:>6.1f}% {acc.mean()*100:>6.1f}%"
        )

        # Log to CSV
        row = {
            "epoch": epoch,
            "train_loss": f"{train_loss:.6f}",
            "val_loss": f"{val_loss:.6f}",
            "enc_lr": f"{enc_lr:.8f}",
            "dec_lr": f"{dec_lr:.8f}",
            "epoch_time_s": f"{epoch_time:.1f}",
        }
        for m_name, m_vals in [("f1", dice), ("iou", iou), ("precision", prec),
                                ("recall", rec), ("accuracy", acc)]:
            row[f"{m_name}_macro"] = f"{m_vals.mean():.6f}"
            for c, cn in enumerate(class_names):
                row[f"{m_name}_{cn}"] = f"{m_vals[c]:.6f}"
        logger.log(row)

        # Save best model (based on mean Dice)
        if mean_dice > best_dice + CFG["MIN_DELTA"]:
            best_dice = mean_dice
            epochs_no_improve = 0
            save_path = os.path.join(
                CFG["SAVE_DIR"],
                f"best_model_epoch{epoch:02d}_dice{mean_dice:.4f}.pth"
            )
            save_dict = {
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "val_dice": float(mean_dice),
                "val_loss": val_loss,
                "per_class_dice": dice.tolist(),
                "per_class_precision": prec.tolist(),
                "per_class_recall": rec.tolist(),
                "per_class_accuracy": acc.tolist(),
                "per_class_iou": iou.tolist(),
                "cfg": CFG,
            }
            torch.save(save_dict, save_path)
            print(f"  >> Saved BEST model (dice={mean_dice:.4f})")
        else:
            epochs_no_improve += 1
            print(f"  No improvement for {epochs_no_improve} epoch(s) (best dice={best_dice:.4f})")

        # Early stopping
        if CFG["PATIENCE"] > 0 and epochs_no_improve >= CFG["PATIENCE"]:
            print(f"\n>> Early stopping: no improvement in mean dice for {CFG['PATIENCE']} epochs.")
            break

        # Periodic checkpoint
        if epoch % CFG["SAVE_EVERY"] == 0:
            ckpt_path = os.path.join(
                CFG["SAVE_DIR"], f"checkpoint_epoch{epoch:02d}.pth"
            )
            torch.save({
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "cfg": CFG,
            }, ckpt_path)
            print(f"  >> Saved periodic checkpoint: {ckpt_path}")

    print(f"\n{'=' * 66}")
    print(f"Training complete. Best Dice: {best_dice:.4f}")
    print(f"CSV log: {CFG['LOG_CSV']}")
    print(f"Checkpoints: {CFG['SAVE_DIR']}")
    print(f"{'=' * 66}")


if __name__ == "__main__":
    main()
