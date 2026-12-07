import os
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def evaluate_model(
    model_path: str = "assets/final_audio_deepfake_model.joblib",
    data_dir: str = "data/processed",
):
  model = joblib.load(model_path)
  X_test = np.load(os.path.join(data_dir, "X_test.npy"))
  y_test = np.load(os.path.join(data_dir, "y_test.npy"))

  y_pred = model.predict(X_test)
  acc = accuracy_score(y_test, y_pred)

  print(f"Accuracy: {acc:.4f}")
  print("\nConfusion Matrix:")
  print(confusion_matrix(y_test, y_pred))
  print("\nClassification Report:")
  print(classification_report(y_test, y_pred, target_names=["Fake (0)", "Real (1)"]))


if __name__ == "__main__":
  base_dir = os.path.dirname(os.path.abspath(__file__))
  model_file = os.path.join(base_dir, "assets", "final_audio_deepfake_model.joblib")
  proc_dir = os.path.join(base_dir, "data", "processed")
  evaluate_model(model_file, proc_dir)
