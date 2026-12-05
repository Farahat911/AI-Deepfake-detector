import argparse
import os
import joblib
from features import extract_audio_features, is_valid_features


def predict_audio(
    audio_path: str,
    model_path: str = (
        "/content/drive/MyDrive/Deepfake_Detector/audio/hgb_audio_deepfake_model.joblib"
    ),
) -> dict:
  if not os.path.exists(audio_path):
    raise FileNotFoundError(f"Audio file not found: {audio_path}")

  if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file not found: {model_path}")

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

  print("File:", audio_path)
  print("Prediction:", label_text)

  if hasattr(model, "predict_proba"):
    probs = model.predict_proba(x_new)[0]
    result["probabilities"] = {
        "fake_0": float(probs[0]),
        "real_1": float(probs[1]),
    }
    print(f"Probabilities -> Fake (0): {probs[0]:.4f} | Real (1): {probs[1]:.4f}")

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
      default=(
          "/content/drive/MyDrive/Deepfake_Detector/audio/hgb_audio_deepfake_model.joblib"
      ),
      help="Path to the saved .joblib model",
  )
  args = parser.parse_args()

  predict_audio(audio_path=args.audio_path, model_path=args.model_path)