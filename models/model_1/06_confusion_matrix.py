import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent
CKPT_PATH = PROJECT_ROOT / "checkpoints" / "best_resnet50_dd_only.pt"
TEST_CSV = PROJECT_ROOT / "data" / "merged_dataset" / "merged_test.csv"
OUT_IMG = PROJECT_ROOT / "confusion_matrix.png"
THRESHOLD = 0.5


def load_eval03():
  spec = importlib.util.spec_from_file_location(
      "eval03", PROJECT_ROOT / "03_evaluate.py"
  )
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


def print_cm_and_acc(
    y_true: np.ndarray, probs: np.ndarray, threshold: float, title: str
) -> None:
  y_pred = (probs >= threshold).astype(int)

  tn = int(((y_pred == 0) & (y_true == 0)).sum())
  fp = int(((y_pred == 1) & (y_true == 0)).sum())
  fn = int(((y_pred == 0) & (y_true == 1)).sum())
  tp = int(((y_pred == 1) & (y_true == 1)).sum())

  total = max(len(y_true), 1)
  acc = (y_pred == y_true).mean() * 100.0
  real_acc = (tn / max(tn + fp, 1)) * 100.0
  fake_acc = (tp / max(tp + fn, 1)) * 100.0
  bal_acc = (real_acc + fake_acc) / 2.0

  cm_df = pd.DataFrame(
      [[tn, fp], [fn, tp]],
      index=["Actual REAL (0)", "Actual FAKE (1)"],
      columns=["Pred REAL (0)", "Pred FAKE (1)"],
  )

  print(f"\n================ {title} (Threshold={threshold}) ================")
  print(f"Samples      : {len(y_true)}")
  print(f"Accuracy     : {acc:.2f}%")
  print(f"Balanced Acc : {bal_acc:.2f}%  (REAL: {real_acc:.2f}% | FAKE: {fake_acc:.2f}%)")
  print("\nConfusion Matrix (Counts):")
  print(cm_df)
  print("\nConfusion Matrix (% of total):")
  print((cm_df / total * 100.0).round(2))


def save_cm_plot(
    y_true: np.ndarray, probs: np.ndarray, threshold: float, out_path: Path
) -> None:
  try:
    import matplotlib.pyplot as plt
  except ImportError:
    print(
        "\n⚠️ matplotlib غير مثبت؛ تم عرض الجداول في التيرمينال فقط بدون حفظ صورة."
    )
    return

  y_pred = (probs >= threshold).astype(int)
  tn = int(((y_pred == 0) & (y_true == 0)).sum())
  fp = int(((y_pred == 1) & (y_true == 0)).sum())
  fn = int(((y_pred == 0) & (y_true == 1)).sum())
  tp = int(((y_pred == 1) & (y_true == 1)).sum())
  acc = (y_pred == y_true).mean() * 100.0

  cm = np.array([[tn, fp], [fn, tp]])
  labels = ["REAL (0)", "FAKE (1)"]

  fig, ax = plt.subplots(figsize=(6, 5))
  im = ax.imshow(cm, cmap="Blues")
  fig.colorbar(im, ax=ax)

  ax.set_xticks([0, 1])
  ax.set_yticks([0, 1])
  ax.set_xticklabels([f"Pred {l}" for l in labels])
  ax.set_yticklabels([f"Actual {l}" for l in labels])
  ax.set_title(f"Confusion Matrix (th={threshold}) | Acc={acc:.2f}%")

  thresh_val = cm.max() / 2.0 if cm.max() > 0 else 0
  for i in range(2):
    for j in range(2):
      pct = cm[i, j] / max(cm.sum(), 1) * 100.0
      color = "white" if cm[i, j] > thresh_val else "black"
      ax.text(
          j,
          i,
          f"{cm[i, j]}\n({pct:.1f}%)",
          ha="center",
          va="center",
          color=color,
          fontsize=11,
      )

  plt.tight_layout()
  plt.savefig(out_path, dpi=150)
  plt.close(fig)
  print(f"\n💾 تم حفظ رسم الـ Confusion Matrix في: {out_path}")


def main():
  if not CKPT_PATH.exists():
    raise FileNotFoundError(f"Checkpoint غير موجود: {CKPT_PATH}")
  if not TEST_CSV.exists():
    raise FileNotFoundError(f"ملف الاختبار غير موجود: {TEST_CSV}")

  ev = load_eval03()
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  print("Using device:", device)

  df = pd.read_csv(TEST_CSV)
  if "target" not in df.columns and "label" in df.columns:
    df["target"] = (
        df["label"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin({"fake", "1", "ai", "synthetic"})
        .astype(int)
    )

  valid_rows = [
      r
      for r in df.to_dict("records")
      if Path(str(r["filepath"])).exists() and Path(str(r["filepath"])).is_file()
  ]
  if not valid_rows:
    raise RuntimeError("لا توجد صور صالحة في merged_test.csv")

  model = ev.build_model(CKPT_PATH, device)
  transform = ev.get_eval_transform()
  dataset = ev.EvalImageDataset(valid_rows, transform)
  loader = DataLoader(
      dataset,
      batch_size=64,
      shuffle=False,
      num_workers=4,
      pin_memory=(device.type == "cuda"),
  )

  all_probs, all_targets, all_sources = [], [], []
  with torch.no_grad():
    for tensors, targets, sources in loader:
      tensors = tensors.to(device, non_blocking=True)
      with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        p_fake = (
            torch.sigmoid(model(tensors)).squeeze(1).float().cpu().numpy()
        )
      all_probs.append(p_fake)
      all_targets.extend(targets.numpy().tolist())
      all_sources.extend(list(sources))

  probs = np.concatenate(all_probs)
  targets = np.array(all_targets, dtype=int)
  sources = np.array(all_sources)

  print_cm_and_acc(targets, probs, THRESHOLD, "OVERALL TEST")
  for src in sorted(set(sources.tolist())):
    m = sources == src
    print_cm_and_acc(targets[m], probs[m], THRESHOLD, f"SOURCE: {src}")

  save_cm_plot(targets, probs, THRESHOLD, OUT_IMG)


if __name__ == "__main__":
  main()