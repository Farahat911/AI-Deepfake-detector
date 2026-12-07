import os
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def train_model(
    data_dir: str = "data/processed",
    model_out: str = "assets/final_audio_deepfake_model.joblib",
):
  X = np.load(os.path.join(data_dir, "X.npy"))
  y = np.load(os.path.join(data_dir, "y.npy"))

  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, random_state=42, stratify=y
  )

  pipeline = Pipeline([
      ("scaler", StandardScaler()),
      ("clf", HistGradientBoostingClassifier(random_state=42)),
  ])
  pipeline.fit(X_train, y_train)

  os.makedirs(os.path.dirname(model_out), exist_ok=True)
  joblib.dump(pipeline, model_out)

  np.save(os.path.join(data_dir, "X_test.npy"), X_test)
  np.save(os.path.join(data_dir, "y_test.npy"), y_test)
  return pipeline


if __name__ == "__main__":
  base_dir = os.path.dirname(os.path.abspath(__file__))
  proc_dir = os.path.join(base_dir, "data", "processed")
  out_model = os.path.join(base_dir, "assets", "final_audio_deepfake_model.joblib")
  trained = train_model(proc_dir, out_model)
  print("Training completed. Model saved to:", out_model)
