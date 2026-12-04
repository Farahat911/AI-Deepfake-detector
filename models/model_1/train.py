import time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "merged_dataset"
CKPT_DIR = PROJECT_ROOT / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 2
EPOCHS = 5
LR = 3e-4
BALANCE_SOURCES = True  # موازنة تأثير المصادر والفئات أثناء التدريب


def ensure_target_column(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "target" in df.columns:
        df["target"] = pd.to_numeric(df["target"], errors="coerce").fillna(0).astype(int)
        return df

    for col in df.columns:
        col_low = str(col).strip().lower()
        if col_low in {"target", "label", "class", "category", "is_fake", "fake", "y"}:
            s = df[col]
            if pd.api.types.is_numeric_dtype(s):
                df["target"] = pd.to_numeric(s, errors="coerce").fillna(0).astype(int)
                return df
            lowered = s.astype(str).str.strip().str.lower()
            fake_vals = {"fake", "1", "1.0", "ai", "synthetic", "deepfake", "true"}
            real_vals = {"real", "0", "0.0", "authentic", "false"}
            if set(lowered.dropna().unique()).issubset(fake_vals | real_vals):
                df["target"] = lowered.isin(fake_vals).astype(int)
                return df

    raise KeyError(
        f"لم يتم العثور على عمود 'target' أو عمود فئات واضح. الأعمدة الموجودة: {list(df.columns)}"
    )


class DeepfakeDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.paths = self.df["filepath"].astype(str).tolist()
        self.targets = self.df["target"].astype(np.float32).tolist()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.paths[idx]
        target = self.targets[idx]
        with Image.open(img_path) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, torch.tensor(target, dtype=torch.float32)


def make_balanced_sampler(df: pd.DataFrame) -> WeightedRandomSampler:
    df = ensure_target_column(df)
    if "source" not in df.columns:
        df = df.copy()
        df["source"] = "default"

    # حساب حجم كل مجموعة (source, target) لكل صف مباشرة بدون KeyError
    group_counts = df.groupby(["source", "target"], observed=False)["target"].transform("size").to_numpy()
    weights = 1.0 / np.maximum(group_counts, 1)
    weights_tensor = torch.from_numpy(weights.astype(np.float64))
    return WeightedRandomSampler(weights=weights_tensor, num_samples=len(df), replacement=True)


def run_epoch(model, loader, criterion, optimizer, scaler, device, is_train: bool):
    model.train() if is_train else model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True).unsqueeze(1)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, targets)

            if is_train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()
            correct += (preds == targets).sum().item()
            total += targets.size(0)
            total_loss += loss.item() * targets.size(0)

    return total_loss / total, correct / total


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    train_df = ensure_target_column(pd.read_csv(DATA_DIR / "merged_train.csv"))
    val_df = ensure_target_column(pd.read_csv(DATA_DIR / "merged_val.csv"))
    print("Train columns:", list(train_df.columns))

    train_transforms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    eval_transforms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = DeepfakeDataset(train_df, transform=train_transforms)
    val_dataset = DeepfakeDataset(val_df, transform=eval_transforms)

    if BALANCE_SOURCES:
        sampler = make_balanced_sampler(train_df)
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            sampler=sampler,
            num_workers=NUM_WORKERS,
            pin_memory=(device.type == "cuda"),
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=(device.type == "cuda"),
        )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )

    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_ckpt_path = CKPT_DIR / "best_efficientnet_b0.pt"
    best_val_acc = 0.0
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        ep_start = time.time()
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, scaler, device, is_train=True
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, optimizer, scaler, device, is_train=False
        )
        scheduler.step()

        improved = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": val_acc,
                    "val_loss": val_loss,
                },
                best_ckpt_path,
            )
            improved = " (Best saved)"

        ep_mins = (time.time() - ep_start) / 60
        elapsed_mins = (time.time() - start_time) / 60
        print(
            f"Epoch [{epoch}/{EPOCHS}] ({ep_mins:.1f}m | Total: {elapsed_mins:.1f}m) | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc*100:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc*100:.2f}%{improved}"
        )

    print(f"\nDone. Best Val Acc: {best_val_acc*100:.2f}% | Saved to: {best_ckpt_path}")


if __name__ == "__main__":
    main()      