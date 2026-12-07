import os
import numpy as np
from features import extract_audio_features, is_valid_features


def build_dataset(real_dir: str, fake_dir: str, output_dir: str = "data/processed"):
  os.makedirs(output_dir, exist_ok=True)
  X_list = []
  y_list = []

  class_dirs = [(fake_dir, 0), (real_dir, 1)]
  for folder, label in class_dirs:
    if not os.path.exists(folder):
      continue
    for fname in sorted(os.listdir(folder)):
      fpath = os.path.join(folder, fname)
      if not os.path.isfile(fpath):
        continue
      try:
        feat = extract_audio_features(fpath)
        if is_valid_features(feat):
          X_list.append(feat)
          y_list.append(label)
      except Exception:
        continue

  X = np.vstack(X_list)
  y = np.array(y_list, dtype=np.int64)

  np.save(os.path.join(output_dir, "X.npy"), X)
  np.save(os.path.join(output_dir, "y.npy"), y)
  return X, y


if __name__ == "__main__":
  base_dir = os.path.dirname(os.path.abspath(__file__))
  real_folder = os.path.join(base_dir, "data", "raw", "real")
  fake_folder = os.path.join(base_dir, "data", "raw", "fake")
  out_folder = os.path.join(base_dir, "data", "processed")
  X, y = build_dataset(real_folder, fake_folder, out_folder)
  print("Saved dataset -> X shape:", X.shape, "| y shape:", y.shape)
