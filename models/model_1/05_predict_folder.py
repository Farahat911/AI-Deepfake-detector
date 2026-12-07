import argparse
import importlib.util
import os
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch

try:
    from sklearn.metrics import roc_auc_score
except Exception:
    roc_auc_score = None

PROJECT_ROOT = Path(__file__).resolve().parent
IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
DEFAULT_CKPT = PROJECT_ROOT / "checkpoints" / "best_resnet50_dd_only.pt"
DEFAULT_OUT = PROJECT_ROOT / "my_images_preds.csv"


def load_eval_module():
    """نستورد build_model و get_eval_transform من 03_evaluate.py عشان نضمن نفس التحويل بالظبط."""
    spec = importlib.util.spec_from_file_location("eval03", PROJECT_ROOT / "03_evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)


def predict_files(model, files, label, transform, device):
    rows = []
    for p in files:
        try:
            with Image.open(p) as im:
                fmt = (im.format or "").upper()
                quant = getattr(im, "quantization", None)
                q0 = int(quant[0][0]) if (fmt == "JPEG" and quant) else -1
                w, h = im.size
                rgb = im.convert("RGB")
            tensor = transform(rgb).unsqueeze(0).to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                p_fake = float(torch.sigmoid(model(tensor)).item())
            rows.append({
                "filepath": str(p), "name": p.name, "true": label, "p_fake": p_fake,
                "width": w, "height": h, "format": fmt,
                "size_kb": round(os.path.getsize(p) / 1024, 1), "jpeg_q0": q0,
            })
        except Exception as e:
            print(f"⚠️ تعذر قراءة {p.name}: {e}")
    return rows


def report(df: pd.DataFrame, threshold: float) -> None:
    df["pred"] = np.where(df["p_fake"] >= threshold, "fake", "real")
    labeled = df[df["true"].isin(["real", "fake"])].copy()

    print(f"\n=== النتائج (Threshold={threshold}) | إجمالي الصور: {len(df)} ===")
    if len(labeled) == 0:
        print(df[["name", "p_fake", "pred"]].to_string(index=False))
        return

    labeled["correct"] = labeled["pred"] == labeled["true"]
    accs = {}
    for lab in ("real", "fake"):
        sub = labeled[labeled["true"] == lab]
        if len(sub) > 0:
            accs[lab] = sub["correct"].mean() * 100
            print(f"{lab.upper():5s}: {int(sub['correct'].sum())}/{len(sub)} صح ({accs[lab]:.1f}%) | "
                  f"متوسط P(Fake) = {sub['p_fake'].mean():.3f}")
    if len(accs) == 2:
        print(f"Balanced Acc: {(accs['real'] + accs['fake']) / 2:.1f}%")
        if roc_auc_score is not None:
            y = (labeled["true"] == "fake").astype(int)
            print(f"AUC: {roc_auc_score(y, labeled['p_fake']) * 100:.1f}%")

    wrong = labeled[~labeled["correct"]].sort_values("p_fake", ascending=False)
    if len(wrong) > 0:
        print(f"\n--- الصور الغلط ({len(wrong)}) ---")
        for _, r in wrong.iterrows():
            print(f"  حقيقتها {r['true'].upper():4s} | P(Fake)={r['p_fake']:.4f} | "
                  f"{r['width']}x{r['height']} {r['format']} {r['size_kb']}KB q0={r['jpeg_q0']} | {r['name']}")
    else:
        print("\nلا توجد صور غلط 🎉")

    print("\n--- ملخص خصائص الصور (يفيد في فهم سبب الأخطاء) ---")
    summary = labeled.groupby(["true", "correct"]).agg(
        n=("name", "size"),
        median_kb=("size_kb", "median"),
        median_w=("width", "median"),
        median_h=("height", "median"),
    )
    print(summary)


def main():
    ap = argparse.ArgumentParser(description="تنبؤ لكل صورة في مجلدات real/fake مع حفظ النتائج.")
    ap.add_argument("--real", type=str, default=None, help="مجلد الصور الحقيقية")
    ap.add_argument("--fake", type=str, default=None, help="مجلد الصور المزيفة")
    ap.add_argument("--folder", type=str, default=None, help="مجلد بدون تصنيف (للتنبؤ فقط)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--ckpt", type=str, default=str(DEFAULT_CKPT))
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    args = ap.parse_args()

    if not (args.real or args.fake or args.folder):
        ap.error("لازم تحدد --real و/أو --fake، أو --folder")

    ev = load_eval_module()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ev.build_model(Path(args.ckpt), device)
    transform = ev.get_eval_transform()

    rows = []
    for folder, label in ((args.real, "real"), (args.fake, "fake"), (args.folder, "unknown")):
        if not folder:
            continue
        files = list_images(Path(folder))
        print(f"[{label}] {len(files)} صورة في {folder}")
        rows += predict_files(model, files, label, transform, device)

    if not rows:
        print("لا توجد صور للتنبؤ.")
        return

    df = pd.DataFrame(rows)
    report(df, args.threshold)
    df.to_csv(args.out, index=False)
    print(f"\n💾 النتائج لكل صورة محفوظة في: {args.out}")


if __name__ == "__main__":
    main()
