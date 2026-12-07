import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

try:
    from sklearn.metrics import roc_auc_score
except Exception:  # sklearn اختياري
    roc_auc_score = None

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
PROJECT_ROOT = Path(__file__).resolve().parent
CKPT_PATH = PROJECT_ROOT / "checkpoints" / "best_resnet50_dd_only.pt"
TEST_CSV = PROJECT_ROOT / "data" / "merged_dataset" / "merged_test.csv"
IMG_SIZE = 224
RESIZE_SHORT = 256  # لازم يطابق التدريب بالظبط
THRESHOLDS = [0.30, 0.40, 0.50, 0.60, 0.70]


class EvalImageDataset(Dataset):
    def __init__(self, rows: list[dict], transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        p = Path(str(row["filepath"]))
        with Image.open(p) as img:
            img = img.convert("RGB")
        tensor = self.transform(img)
        return tensor, int(row["target"]), str(row.get("source", "unknown"))


def build_model(ckpt_path: Path, device: torch.device, arch: str | None = None) -> nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    detected_arch = arch or (ckpt.get("arch") if isinstance(ckpt, dict) else None)
    if not detected_arch:
        detected_arch = (
            "resnet50"
            if any(k.startswith("layer1.") or k.startswith("fc.") for k in state_dict.keys())
            else "efficientnet_b0"
        )

    if detected_arch.lower() == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 1)
    elif detected_arch.lower() == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    else:
        raise ValueError(f"معمارية غير مدعومة: {detected_arch}")

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def get_eval_transform():
    # نفس تحويل الـ eval في التدريب: توحيد الضلع الأقصر ثم crop بدون تشويه المقاس
    return transforms.Compose([
        transforms.Resize(RESIZE_SHORT),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def predict_single_image(model: nn.Module, img_path: Path, transform, device: torch.device, threshold: float = 0.5):
    if not img_path.exists():
        raise FileNotFoundError(f"الصورة غير موجودة: {img_path}")
    with Image.open(img_path) as img:
        img = img.convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device, non_blocking=True)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        prob_fake = torch.sigmoid(model(tensor)).item()
    pred_label = "FAKE" if prob_fake >= threshold else "REAL"
    confidence = prob_fake if pred_label == "FAKE" else (1.0 - prob_fake)
    return pred_label, prob_fake, confidence


def evaluate_folder(model: nn.Module, folder: Path, transform, device: torch.device, threshold: float = 0.5):
    files = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
    if not files:
        print(f"لا توجد صور في المجلد: {folder}")
        return
    fake_count = 0
    real_count = 0
    probs = []
    for f in files:
        pred, p_fake, _ = predict_single_image(model, f, transform, device, threshold)
        probs.append(p_fake)
        if pred == "FAKE":
            fake_count += 1
        else:
            real_count += 1
    total = len(files)
    print(f"\n=== Folder Eval: {folder} (Total: {total} | Threshold: {threshold}) ===")
    print(
        f"Predicted REAL: {real_count} ({real_count/total*100:.2f}%) | "
        f"Predicted FAKE: {fake_count} ({fake_count/total*100:.2f}%)"
    )
    print(f"Avg Fake Prob: {np.mean(probs):.4f} | Min: {np.min(probs):.4f} | Max: {np.max(probs):.4f}")


def compute_metrics(probs: np.ndarray, targets: np.ndarray, threshold: float):
    preds = (probs >= threshold).astype(int)
    real_mask = targets == 0
    fake_mask = targets == 1
    fpr = (preds[real_mask] == 1).mean() * 100.0 if real_mask.sum() > 0 else 0.0
    fnr = (preds[fake_mask] == 0).mean() * 100.0 if fake_mask.sum() > 0 else 0.0
    acc = (preds == targets).mean() * 100.0
    bal_acc = ((100.0 - fpr) + (100.0 - fnr)) / 2.0
    tp = int(((preds == 1) & (targets == 1)).sum())
    tn = int(((preds == 0) & (targets == 0)).sum())
    fp = int(((preds == 1) & (targets == 0)).sum())
    fn = int(((preds == 0) & (targets == 1)).sum())
    return acc, bal_acc, fpr, fnr, tp, tn, fp, fn


def safe_auc(targets: np.ndarray, probs: np.ndarray) -> float:
    if roc_auc_score is None or len(np.unique(targets)) < 2:
        return float("nan")
    return float(roc_auc_score(targets, probs)) * 100.0


def evaluate_test_csv(model: nn.Module, csv_path: Path, transform, device: torch.device,
                      threshold: float = 0.5, save_preds: Path | None = None):
    if not csv_path.exists():
        print(f"ملف الاختبار غير موجود: {csv_path}")
        return
    df = pd.read_csv(csv_path)
    if "target" not in df.columns and "label" in df.columns:
        df["target"] = (
            df["label"].astype(str).str.strip().str.lower().isin({"fake", "1", "ai", "synthetic"}).astype(int)
        )

    valid_rows = []
    for row in df.to_dict("records"):
        p = Path(str(row["filepath"]))
        if p.exists() and p.is_file():
            valid_rows.append(row)

    if not valid_rows:
        print("لا توجد ملفات صالحة في CSV للاختبار.")
        return

    dataset = EvalImageDataset(valid_rows, transform)
    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=False,
        num_workers=4,
        pin_memory=(device.type == "cuda"),
    )

    all_probs = []
    valid_targets = []
    valid_sources = []

    with torch.no_grad():
        for tensors, targets, sources in loader:
            tensors = tensors.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                p_fake = torch.sigmoid(model(tensors)).squeeze(1).float().cpu().numpy()
            all_probs.append(p_fake)
            valid_targets.extend(targets.numpy().tolist())
            valid_sources.extend(list(sources))

    probs_arr = np.concatenate(all_probs)
    targets_arr = np.array(valid_targets)
    sources_arr = np.array(valid_sources)

    if save_preds is not None:
        out_df = pd.DataFrame(valid_rows)
        out_df["prob"] = probs_arr
        out_df.to_csv(save_preds, index=False)
        print(f"\n💾 تم حفظ توقعات كل صورة في: {save_preds}")

    acc, bal, fpr, fnr, tp, tn, fp, fn = compute_metrics(probs_arr, targets_arr, threshold)
    print(f"\n=== TEST CSV EVAL (Threshold={threshold}) | N={len(targets_arr)} ===")
    print(
        f"Overall -> Acc: {acc:.2f}% | BalAcc: {bal:.2f}% | AUC: {safe_auc(targets_arr, probs_arr):.2f}% | "
        f"FPR (Real->Fake): {fpr:.2f}% | FNR (Fake->Real): {fnr:.2f}%"
    )
    print(f"Confusion -> TP: {tp} | TN: {tn} | FP: {fp} | FN: {fn}")

    print("\n--- Per Source ---")
    print("  dd-train-pool = iid (نفس توزيع التدريب) | dd-test-pool = shift (real بمصدر/ضغط مختلف)")
    for src in sorted(set(sources_arr.tolist())):
        m = sources_arr == src
        s_acc, s_bal, s_fpr, s_fnr, *_ = compute_metrics(probs_arr[m], targets_arr[m], threshold)
        s_auc = safe_auc(targets_arr[m], probs_arr[m])
        print(
            f"  - {src:14s} | N: {int(m.sum()):5d} | Acc: {s_acc:6.2f}% | Bal: {s_bal:6.2f}% | "
            f"AUC: {s_auc:6.2f}% | FPR: {s_fpr:6.2f}% | FNR: {s_fnr:6.2f}%"
        )

    print("\n--- Threshold Sweep (per source: Bal / FPR / FNR) ---")
    for src in sorted(set(sources_arr.tolist())):
        m = sources_arr == src
        print(f"  [{src}]")
        for th in THRESHOLDS:
            _, t_bal, t_fpr, t_fnr, *_ = compute_metrics(probs_arr[m], targets_arr[m], th)
            print(f"    th={th:.2f} -> Bal: {t_bal:6.2f}% | FPR: {t_fpr:6.2f}% | FNR: {t_fnr:6.2f}%")

    # متوسط احتمالية Fake لكل فئة/مصدر: بيكشف الانحياز حتى لو الـ threshold مناسب
    print("\n--- Avg P(Fake) by source/label ---")
    summary = (
        pd.DataFrame({"source": sources_arr, "target": targets_arr, "prob": probs_arr})
        .groupby(["source", "target"])["prob"]
        .agg(["count", "mean", "median"])
        .round(4)
    )
    print(summary)


def main():
    parser = argparse.ArgumentParser(description="Evaluate deepfake checkpoint.")
    parser.add_argument("--image", type=str, default=None, help="مسار صورة واحدة للاختبار")
    parser.add_argument("--folder", type=str, default=None, help="مسار مجلد صور للاختبار")
    parser.add_argument("--test-csv", action="store_true", help="تقييم على merged_test.csv")
    parser.add_argument("--save-preds", action="store_true",
                        help="يحفظ احتمالية كل صورة في test_preds.csv للتحليل")
    parser.add_argument("--threshold", type=float, default=0.5, help="عتبة التصنيف كـ FAKE (الافتراضي 0.5)")
    parser.add_argument("--ckpt", type=str, default=str(CKPT_PATH), help="مسار ملف الـ checkpoint")
    parser.add_argument(
        "--arch",
        type=str,
        default=None,
        choices=["resnet50", "efficientnet_b0"],
        help="تحديد المعمارية يدوياً إذا لزم",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_file = Path(args.ckpt)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint غير موجود: {ckpt_file}")

    model = build_model(ckpt_file, device, arch=args.arch)
    transform = get_eval_transform()

    if args.image:
        img_path = Path(args.image)
        pred, p_fake, conf = predict_single_image(model, img_path, transform, device, args.threshold)
        print(f"\nImage : {img_path}")
        print(f"Pred  : {pred} (Confidence: {conf*100:.2f}%)")
        print(f"P(Fake): {p_fake:.4f} | P(Real): {1.0 - p_fake:.4f} | Threshold: {args.threshold}")

    if args.folder:
        evaluate_folder(model, Path(args.folder), transform, device, args.threshold)

    if args.test_csv or (not args.image and not args.folder):
        evaluate_test_csv(
            model, TEST_CSV, transform, device, args.threshold,
            save_preds=(TEST_CSV.parent / "test_preds.csv") if args.save_preds else None,
        )


if __name__ == "__main__":
    main()
