import io
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "merged_dataset"
CKPT_DIR = PROJECT_ROOT / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 224
RESIZE_SHORT = 256          # بنوحّد الضلع الأقصر قبل أي حاجة (الداتا فيها صور لحد 3500px)
BATCH_SIZE = 32
NUM_WORKERS = 6
EPOCHS = 10
LR_BACKBONE = 3e-5
LR_HEAD = 1e-3

# نفس الاسم اللي سكربت التقييم بيقراه
BEST_CKPT_OUT = CKPT_DIR / "best_resnet50_dd_only.pt"
LAST_CKPT_OUT = CKPT_DIR / "last_resnet50_dd_only.pt"

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def format_eta(seconds: float) -> str:
    if seconds <= 0 or np.isinf(seconds) or np.isnan(seconds):
        return "00:00"
    mins, secs = divmod(int(seconds), 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs:d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def render_progress_bar(current: int, total: int, width: int = 24) -> str:
    if total <= 0:
        return f"[{'-' * width}] 0.0%"
    ratio = min(max(current / total, 0.0), 1.0)
    filled = int(round(ratio * width))
    bar = "#" * filled + "-" * (width - filled)
    return f"[{bar}] {ratio * 100:5.1f}% ({current}/{total})"


# ---------- Augmentations بتتطبق على الفئتين بنفس الاحتمال ----------
# الهدف: يمنع الموديل من استخدام جودة JPEG أو المقاس الأصلي كدليل على الفئة.

class RandomRescale:
    def __init__(self, p: float = 0.5, scale: tuple[float, float] = (0.8, 1.3)):
        self.p = p
        self.scale = scale

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        s = random.uniform(*self.scale)
        w, h = img.size
        nw, nh = max(32, int(round(w * s))), max(32, int(round(h * s)))
        method = random.choice([Image.BILINEAR, Image.BICUBIC, Image.LANCZOS])
        return img.resize((nw, nh), method)


class RandomJPEG:
    def __init__(self, p: float = 0.9, quality: tuple[int, int] = (30, 95)):
        self.p = p
        self.quality = quality

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(*self.quality))
        buf.seek(0)
        with Image.open(buf) as im:
            return im.convert("RGB")


class DeepfakeDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.paths = self.df["filepath"].astype(str).tolist()
        self.targets = self.df["target"].astype(np.float32).tolist()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, torch.tensor(self.targets[idx], dtype=torch.float32)


def run_epoch(model, loader, criterion, optimizer, scaler, device,
              is_train: bool, epoch_idx: int, total_epochs: int, tag: str = ""):
    model.train() if is_train else model.eval()
    total_loss = 0.0
    correct = total = 0
    real_correct = real_total = 0
    fake_correct = fake_total = 0

    phase = "TRAIN" if is_train else (tag or "VAL  ")
    num_batches = len(loader)
    log_every = max(1, num_batches // 6)
    phase_start = time.time()

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch_idx, (images, targets) in enumerate(loader, start=1):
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

            preds = (torch.sigmoid(logits) >= 0.5).float()
            hit = (preds == targets)
            n = targets.size(0)

            correct += hit.sum().item()
            total += n
            total_loss += loss.item() * n
            real_m = targets == 0
            fake_m = targets == 1
            real_correct += (hit & real_m).sum().item()
            real_total += real_m.sum().item()
            fake_correct += (hit & fake_m).sum().item()
            fake_total += fake_m.sum().item()

            if batch_idx % log_every == 0 or batch_idx == num_batches:
                elapsed = time.time() - phase_start
                speed = total / max(elapsed, 1e-6)
                eta_str = format_eta((num_batches - batch_idx) * (elapsed / batch_idx))
                bar = render_progress_bar(batch_idx, num_batches)
                print(
                    f"  [Ep {epoch_idx}/{total_epochs} | {phase}] {bar} | "
                    f"Loss: {total_loss / max(total, 1):.4f} | "
                    f"Acc: {correct / max(total, 1) * 100:.2f}% | "
                    f"{speed:.1f} img/s | ETA: {eta_str}",
                    flush=True,
                )

    real_acc = real_correct / max(real_total, 1)
    fake_acc = fake_correct / max(fake_total, 1)
    return {
        "loss": total_loss / max(total, 1),
        "acc": correct / max(total, 1),
        "real_acc": real_acc,
        "fake_acc": fake_acc,
        "bal_acc": (real_acc + fake_acc) / 2,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    train_df = pd.read_csv(DATA_DIR / "merged_train.csv")
    val_iid_df = pd.read_csv(DATA_DIR / "merged_val.csv")
    val_shift_df = pd.read_csv(DATA_DIR / "merged_val_shift.csv")
    print(f"Train rows: {len(train_df)} | Val iid: {len(val_iid_df)} | Val shift: {len(val_shift_df)}")
    print(train_df.groupby(["source", "label"]).size())

    train_transforms = transforms.Compose([
        transforms.Resize(RESIZE_SHORT),
        RandomRescale(p=0.5, scale=(0.8, 1.3)),
        RandomJPEG(p=0.9, quality=(30, 95)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(IMG_SIZE, pad_if_needed=True, padding_mode="reflect"),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_transforms = transforms.Compose([
        transforms.Resize(RESIZE_SHORT),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    train_loader = DataLoader(
        DeepfakeDataset(train_df, train_transforms),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"), persistent_workers=NUM_WORKERS > 0,
    )
    def make_val_loader(df):
        return DataLoader(
            DeepfakeDataset(df, eval_transforms),
            batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
            pin_memory=(device.type == "cuda"), persistent_workers=NUM_WORKERS > 0,
        )

    val_iid_loader = make_val_loader(val_iid_df)
    val_shift_loader = make_val_loader(val_shift_df)

    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model = model.to(device)

    head_params = list(model.fc.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": LR_BACKBONE},
            {"params": head_params, "lr": LR_HEAD},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-7)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_bal_acc = 0.0
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        ep_start = time.time()
        print(f"\n==================== ResNet-50 Epoch [{epoch}/{EPOCHS}] ====================", flush=True)

        tr = run_epoch(model, train_loader, criterion, optimizer, scaler, device,
                       True, epoch, EPOCHS)
        vi = run_epoch(model, val_iid_loader, criterion, optimizer, scaler, device,
                       False, epoch, EPOCHS, tag="VAL-I")
        vs = run_epoch(model, val_shift_loader, criterion, optimizer, scaler, device,
                       False, epoch, EPOCHS, tag="VAL-S")
        sel = (vi["bal_acc"] + vs["bal_acc"]) / 2   # معيار اختيار أحسن checkpoint
        scheduler.step()

        ckpt_payload = {
            "arch": "resnet50",
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_iid_bal_acc": vi["bal_acc"],
            "val_shift_bal_acc": vs["bal_acc"],
            "val_sel": sel,
        }
        torch.save(ckpt_payload, LAST_CKPT_OUT)

        improved = ""
        if sel > best_bal_acc:
            best_bal_acc = sel
            torch.save(ckpt_payload, BEST_CKPT_OUT)
            improved = " | (Best saved)"

        ep_mins = (time.time() - ep_start) / 60
        elapsed_mins = (time.time() - start_time) / 60
        total_eta = format_eta((EPOCHS - epoch) * ((time.time() - start_time) / epoch))

        print(
            f"--> Ep [{epoch}/{EPOCHS}] | LR bb/head: "
            f"{optimizer.param_groups[0]['lr']:.1e}/{optimizer.param_groups[1]['lr']:.1e} | "
            f"Train Acc: {tr['acc']*100:.2f}% | "
            f"VAL-iid R/F/Bal: {vi['real_acc']*100:.1f}/{vi['fake_acc']*100:.1f}/{vi['bal_acc']*100:.1f}% | "
            f"VAL-shift R/F/Bal: {vs['real_acc']*100:.1f}/{vs['fake_acc']*100:.1f}/{vs['bal_acc']*100:.1f}% | "
            f"Ep: {ep_mins:.1f}m | "
            f"Elapsed: {elapsed_mins:.1f}m | ETA: {total_eta}{improved}",
            flush=True,
        )

    print(f"\nDone. Best Val Balanced Acc (avg iid+shift): {best_bal_acc*100:.2f}% | Best Saved to: {BEST_CKPT_OUT}")


if __name__ == "__main__":
    main()
