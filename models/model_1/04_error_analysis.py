from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
PREDS_CSV = PROJECT_ROOT / "data" / "merged_dataset" / "test_preds.csv"
THRESHOLD = 0.5
TOP_N = 20


def table(sub: pd.DataFrame, key: str, title: str) -> None:
    g = sub.groupby(key, observed=True).agg(
        n=("err", "size"),
        errors=("err", "sum"),
        err_rate=("err", "mean"),
        mean_p_fake=("prob", "mean"),
    )
    total_err = max(int(sub["err"].sum()), 1)
    g["err_rate"] = (g["err_rate"] * 100).round(2)
    g["share_of_errors"] = (g["errors"] / total_err * 100).round(1)
    g["mean_p_fake"] = g["mean_p_fake"].round(3)
    print(f"\n--- {title} ---")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(g)


def add_groups(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    w, h = df["width"], df["height"]
    df["dims"] = np.where((w == 256) & (h == 256), "256x256", "other")
    df["min_side"] = pd.cut(
        np.minimum(w, h),
        [0, 255, 256, 512, 1024, 1e9],
        labels=["<256", "=256", "257-512", "513-1024", ">1024"],
    )
    df["aspect"] = np.where(w == h, "square", "non-square")
    df["size_quartile"] = pd.qcut(df["file_size_kb"], 4, duplicates="drop").astype(str)
    return df


def main():
    if not PREDS_CSV.exists():
        raise FileNotFoundError(
            f"{PREDS_CSV} مش موجود. شغّل الأول: python 03_evaluate.py --test-csv --save-preds"
        )
    df = pd.read_csv(PREDS_CSV)
    needed = {"width", "height", "file_size_kb", "jpeg_q0", "img_format", "prob", "target", "source"}
    missing = needed - set(df.columns)
    if missing:
        raise KeyError(f"أعمدة ناقصة في الـ CSV (أعد تشغيل 01_prepare_data.py): {missing}")

    df["pred"] = (df["prob"] >= THRESHOLD).astype(int)
    df["err"] = df["pred"] != df["target"]
    df = add_groups(df)

    # ---------- الـ real في الـ shift (مصدر المشكلة) ----------
    real_shift = df[(df["target"] == 0) & (df["source"] == "dd-test-pool")]
    print(f"=== REAL من dd-test-pool | N={len(real_shift)} | "
          f"FP={int(real_shift['err'].sum())} ({real_shift['err'].mean()*100:.2f}%) | th={THRESHOLD} ===")
    table(real_shift, "dims", "حسب المقاس (256x256 ولا غيره)")
    table(real_shift, "min_side", "حسب أقصر ضلع")
    table(real_shift, "aspect", "مربعة ولا لأ")
    table(real_shift, "jpeg_q0", "حسب جودة JPEG (q0 أقل = جودة أعلى، -1 = مش JPEG)")
    table(real_shift, "img_format", "حسب الفورمات")
    table(real_shift, "size_quartile", "حسب حجم الملف (KB)")

    # ---------- الـ fake في الـ shift للمقارنة ----------
    fake_shift = df[(df["target"] == 1) & (df["source"] == "dd-test-pool")]
    print(f"\n=== FAKE من dd-test-pool | N={len(fake_shift)} | "
          f"FN={int(fake_shift['err'].sum())} ({fake_shift['err'].mean()*100:.2f}%) ===")
    table(fake_shift, "dims", "حسب المقاس")

    # ---------- أسوأ الأخطاء: افتحها بنفسك ----------
    worst = real_shift[real_shift["err"]].sort_values("prob", ascending=False).head(TOP_N)
    print(f"\n=== أعلى {TOP_N} Real اتصنفوا Fake بأعلى ثقة (افتحهم وشوفهم) ===")
    for _, r in worst.iterrows():
        print(f"  p_fake={r['prob']:.4f} | {int(r['width'])}x{int(r['height'])} | "
              f"{r['file_size_kb']}KB | q0={int(r['jpeg_q0'])} | {r['filepath']}")

    out = PROJECT_ROOT / "data" / "merged_dataset" / "worst_false_positives.csv"
    real_shift[real_shift["err"]].sort_values("prob", ascending=False).to_csv(out, index=False)
    print(f"\n💾 كل الـ false positives (للـ real shift) محفوظة في: {out}")


if __name__ == "__main__":
    main()
