import argparse
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def evaluate_model(
    save_dir: str = "/content/drive/MyDrive/Deepfake_Detector/audio",
    bundle_path: str | None = None,
    metadata_path: str | None = None,
    output_cm_path: str | None = None,
) -> pd.DataFrame:
  if bundle_path is None:
    bundle_path = os.path.join(save_dir, "hgb_eval_bundle.joblib")

  bundle = joblib.load(bundle_path)
  y_test = bundle["y_test"]
  y_pred_hgb = bundle["y_pred_hgb"]
  valid_idx = bundle["valid_idx"]
  test_idx = bundle["test_idx"]
  meta_path = metadata_path or bundle.get(
      "metadata_path", os.path.join(save_dir, "metadata.csv")
  )

  print("=== HistGradientBoosting Results ===")
  print("Accuracy:", round(accuracy_score(y_test, y_pred_hgb), 4))
  print("F1 Score:", round(f1_score(y_test, y_pred_hgb), 4))
  print("\nClassification Report:")
  print(
      classification_report(y_test, y_pred_hgb, target_names=["Fake (0)", "Real (1)"])
  )

  cm_hgb = confusion_matrix(y_test, y_pred_hgb)
  print("Confusion Matrix:\n", cm_hgb)

  disp_hgb = ConfusionMatrixDisplay(
      confusion_matrix=cm_hgb, display_labels=["Fake (0)", "Real (1)"]
  )
  fig, ax = plt.subplots(figsize=(6, 5))
  disp_hgb.plot(cmap="Blues", ax=ax, values_format="d")
  ax.set_title("Confusion Matrix - HistGradientBoosting", fontsize=13, pad=12)
  plt.tight_layout()

  if output_cm_path is None:
    output_cm_path = os.path.join(save_dir, "confusion_matrix_hgb.png")
  os.makedirs(os.path.dirname(output_cm_path), exist_ok=True)
  plt.savefig(output_cm_path, dpi=300)
  print("Saved confusion matrix image to:", output_cm_path)
  plt.show()

  df = pd.read_csv(meta_path)
  eval_df = df.iloc[np.array(valid_idx)[test_idx]].copy().reset_index(drop=True)
  eval_df["y_true"] = y_test
  eval_df["y_pred"] = y_pred_hgb
  eval_df["correct"] = (eval_df["y_true"] == eval_df["y_pred"]).astype(int)

  gen_summary = (
      eval_df.groupby(["generator", "label_name"])
      .agg(total=("correct", "count"), correct_preds=("correct", "sum"))
      .assign(accuracy=lambda x: (x["correct_preds"] / x["total"]).round(4))
      .sort_values(by=["accuracy", "total"], ascending=[True, False])
  )

  print("\n=== Performance by Generator (Test Set) ===")
  print(gen_summary)
  return gen_summary


if __name__ == "__main__":
  parser = argparse.ArgumentParser(
      description="Evaluate trained HistGradientBoosting audio deepfake model."
  )
  parser.add_argument(
      "--save-dir", default="/content/drive/MyDrive/Deepfake_Detector/audio"
  )
  parser.add_argument("--bundle-path", default=None)
  parser.add_argument("--metadata-path", default=None)
  parser.add_argument("--output-cm-path", default=None)
  args = parser.parse_args()

  evaluate_model(
      save_dir=args.save_dir,
      bundle_path=args.bundle_path,
      metadata_path=args.metadata_path,
      output_cm_path=args.output_cm_path,
  )