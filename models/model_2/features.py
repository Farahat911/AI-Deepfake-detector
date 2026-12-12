import librosa
import numpy as np
import soundfile as sf


def _load_audio_mono(file_path: str, sr: int) -> np.ndarray:
  try:
    data, orig_sr = sf.read(file_path, dtype="float32", always_2d=False)
    y = np.asarray(data, dtype=np.float32)
    if y.ndim > 1:
      y = librosa.to_mono(y.T)
    if orig_sr != sr and y.size > 0:
      y = librosa.resample(y=y, orig_sr=orig_sr, target_sr=sr)
    return y
  except Exception:
    y, _ = librosa.load(file_path, sr=sr, mono=True)
    return np.asarray(y, dtype=np.float32)


def extract_audio_features(
    file_path: str, sr: int = 16000, n_mfcc: int = 20
) -> np.ndarray:
  y = _load_audio_mono(file_path=file_path, sr=sr)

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
  return not (np.isnan(feat).any() or np.isinf(feat).any())
