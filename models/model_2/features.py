import librosa
import numpy as np


def extract_audio_features(
    file_path: str, sr: int = 16000, n_mfcc: int = 20
) -> np.ndarray:
  """Extract a 90-dimensional statistical feature vector from an audio file."""
  y, _ = librosa.load(file_path, sr=sr, mono=True)

  mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
  delta_mfcc = librosa.feature.delta(mfcc)

  zcr = librosa.feature.zero_crossing_rate(y=y)
  centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
  bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
  rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
  rms = librosa.feature.rms(y=y)

  feats = []
  for arr in [mfcc, delta_mfcc, zcr, centroid, bandwidth, rolloff, rms]:
    feats.append(np.mean(arr, axis=1))
    feats.append(np.std(arr, axis=1))

  return np.hstack(feats)


def is_valid_features(feat: np.ndarray) -> bool:
  """Return True if extracted features contain no NaN or Inf values."""
  return not (np.isnan(feat).any() or np.isinf(feat).any())[cite: 7, 8, 20]