from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "merged_dataset"
CKPT_DIR = PROJECT_ROOT / "checkpoints"
CKPT_PATH = CKPT_DIR / "best_efficientnet_b0.pt"

IMG_SIZE = 224
BATCH_SIZE = 64
NUM_WORKERS = 2


class EvalDataset(Dataset):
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


def print_confusion_matrix(title: str, cm: np.ndarray) -> None:
    tn, fp, fn, tp = cm.ravel()
    print(f"--- Confusion Matrix: {title} ---")
    print("                 | Pred: Real (0) | Pred: Fake (1)")
    print(f"Actual: Real (0) | {tn:14d} | {fp:14d}")
    print(f"Actual: Fake (1) | {fn:14d} | {tp:14d}")
    print(f"[TN={tn}, FP={fp} | FN={fn}, TP={tp}]\n")


def print_metrics(title: str, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    auc = roc_auc_score(y_true, y_prob)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    print(f"=== {title} (n={len(y_true)}) ===")
    print(f"Accuracy : {acc*100:.2f}%")
    print(f"Precision: {prec*100:.2f}% | Recall: {rec*100:.2f}% | F1: {f1*100:.2f}% | ROC-AUC: {auc:.4f}")
    print_confusion_matrix(title, cm)
    return cm


def save_cm_figure(cms: list[tuple[str, np.ndarray]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, len(cms), figsize=(5.5 * len(cms), 4.5))
    if len(cms) == 1:
        axes = [axes]

    for ax, (title, cm) in zip(axes, cms):
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(title)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Real (0)", "Pred Fake (1)"])
        ax.set_yticklabels(["True Real (0)", "True Fake (1)"])
        thresh = cm.max() / 2.0 if cm.size > 0 else 0
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > thresh else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=11, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"✅ تم حفظ صورة مصفوفات الالتباس في: {out_path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_df = pd.read_csv(DATA_DIR / "merged_test.csv")

    eval_transforms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    test_dataset = EvalDataset(test_df, transform=eval_transforms)
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )

    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    ckpt = torch.load(CKPT_PATH, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device).eval()

    print(f"تم تحميل أفضل موديل من Epoch {ckpt.get('epoch')} (Val Acc: {ckpt.get('val_acc', 0)*100:.2f}%)\n")

    all_probs, all_targets = [], []
    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(images)
                probs = torch.sigmoid(logits).squeeze(1)
            all_probs.extend(probs.cpu().numpy())
            all_targets.extend(targets.numpy())

    probs_arr = np.array(all_probs)
    targets_arr = np.array(all_targets).astype(int)
    preds_arr = (probs_arr >= 0.5).astype(int)

    cm_overall = print_metrics("OVERALL TEST", targets_arr, preds_arr, probs_arr)
    cms_to_plot = [("OVERALL TEST", cm_overall)]

    sources_arr = test_df["source"].astype(str).values
    for src in np.unique(sources_arr):
        mask = sources_arr == src
        cm_src = print_metrics(f"SOURCE: {src}", targets_arr[mask], preds_arr[mask], probs_arr[mask])
        cms_to_plot.append((f"SOURCE: {src}", cm_src))

    save_cm_figure(cms_to_plot, CKPT_DIR / "confusion_matrices.png")

    dd_mask = sources_arr == "deepdetect-2025"
    cf_mask = sources_arr == "cifake"
    print("\n=== مقارنة العتبات (THRESHOLDS) ===")
    for th in [0.50, 0.65, 0.75, 0.85, 0.90]:
        y_all = (probs_arr >= th).astype(int)
        cm_all = confusion_matrix(targets_arr, y_all, labels=[0, 1])
        acc_all = accuracy_score(targets_arr, y_all)

        y_cf = (probs_arr[cf_mask] >= th).astype(int)
        acc_cf = accuracy_score(targets_arr[cf_mask], y_cf)

        y_dd = (probs_arr[dd_mask] >= th).astype(int)
        cm_dd = confusion_matrix(targets_arr[dd_mask], y_dd, labels=[0, 1])
        acc_dd = accuracy_score(targets_arr[dd_mask], y_dd)
        prec_dd, rec_dd, f1_dd, _ = precision_recall_fscore_support(
            targets_arr[dd_mask], y_dd, average="binary", zero_division=0
        )
        print(
            f"TH={th:.2f} | OVERALL Acc={acc_all*100:.2f}% (FP={cm_all[0,1]}, FN={cm_all[1,0]}) "
            f"| CIFAKE Acc={acc_cf*100:.2f}% "
            f"| DD Acc={acc_dd*100:.2f}% P={prec_dd*100:.1f}% R={rec_dd*100:.1f}% F1={f1_dd*100:.1f}% (FP={cm_dd[0,1]}, FN={cm_dd[1,0]})"
        )


if __name__ == "__main__":
    main()
    