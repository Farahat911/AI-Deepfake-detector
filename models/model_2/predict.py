import argparse
import json
import os
import sys
import joblib
import sklearn._loss
from features import extract_audio_features, is_valid_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.join(
    BASE_DIR, "assets", "final_audio_deepfake_model.joblib"
)


def predict_audio(
    audio_path: str,
    model_path: str = DEFAULT_MODEL_PATH,
) -> dict:
  if not os.path.exists(audio_path):
    raise FileNotFoundError(f"Audio file not found: {audio_path}")

  if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file not found: {model_path}")

  if not hasattr(sklearn._loss, "CyHalfBinomialLoss") and hasattr(
      sklearn._loss, "HalfBinomialLoss"
  ):
    sklearn._loss.CyHalfBinomialLoss = sklearn._loss.HalfBinomialLoss

  sys.modules.setdefault("_loss", sklearn._loss)
  model = joblib.load(model_path)
  feat = extract_audio_features(audio_path)

  if not is_valid_features(feat):
    raise ValueError(f"Invalid feature values extracted from: {audio_path}")

  x_new = feat.reshape(1, -1)
  pred = int(model.predict(x_new)[0])
  label_text = "Real (1)" if pred == 1 else "Fake (0)"

  result = {
      "file": audio_path,
      "prediction": pred,
      "label_name": label_text,
      "probabilities": None,
  }

  print(f"Result: {label_text}")

  if hasattr(model, "predict_proba"):
    probs = model.predict_proba(x_new)[0]
    result["probabilities"] = {
        "fake_0": float(probs[0]),
        "real_1": float(probs[1]),
    }

  return result


if __name__ == "__main__":
  parser = argparse.ArgumentParser(
      description="Predict whether an audio sample is real or deepfake."
  )
  parser.add_argument(
      "--audio-path",
      required=True,
      help="Path to the input audio file (.wav, .mp3, .flac, etc.)",
  )
  parser.add_argument(
      "--model-path",
      default=DEFAULT_MODEL_PATH,
      help="Path to the saved .joblib model",
  )
  parser.add_argument(
      "--json",
      action="store_true",
      help="Print the full result as a JSON line (used by the web interface).",
  )
  args = parser.parse_args()

  result = predict_audio(audio_path=args.audio_path, model_path=args.model_path)
  if args.json:
    print(json.dumps(result, ensure_ascii=False))