import argparse
import hashlib
import os
import shutil
import kagglehub
import librosa
import pandas as pd
import soundfile as sf

AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")


def get_md5(file_path: str) -> str:
  h = hashlib.md5()
  with open(file_path, "rb") as f:
    for chunk in iter(lambda: f.read(8192), b""):
      h.update(chunk)
  return h.hexdigest()


def prepare_dataset(
    clean_dir: str = "/content/clean_audio",
    target_sr: int = 16000,
    min_sec: float = 0.5,
    max_sec: float = 8.0,
    top_db: int = 25,
    drive_save_dir: str | None = None,
) -> pd.DataFrame:
  source_dir = kagglehub.dataset_download(
      "adarshsingh0903/audio-deepfake-detection-dataset"
  )
  print("Path to dataset files:", source_dir)

  os.makedirs(clean_dir, exist_ok=True)

  seen_hashes = set()
  records = []
  duplicates_count = 0
  short_count = 0

  for root, _, files in os.walk(source_dir):
    for fname in sorted(files):
      if not fname.lower().endswith(AUDIO_EXTS):
        continue

      src_path = os.path.join(root, fname)
      file_hash = get_md5(src_path)

      if file_hash in seen_hashes:
        duplicates_count += 1
        continue
      seen_hashes.add(file_hash)

      folder_name = os.path.basename(root)
      label = 1 if folder_name.lower() == "real_samples" else 0
      class_dir = "real" if label == 1 else "fake"

      try:
        y, _ = librosa.load(src_path, sr=target_sr, mono=True)
        y, _ = librosa.effects.trim(y, top_db=top_db)

        if len(y) < int(min_sec * target_sr):
          short_count += 1
          continue

        max_samples = int(max_sec * target_sr)
        if len(y) > max_samples:
          y = y[:max_samples]

        out_folder = os.path.join(clean_dir, class_dir)
        os.makedirs(out_folder, exist_ok=True)

        base_name = os.path.splitext(fname)[0]
        out_name = f"{folder_name}_{base_name}.wav"
        out_path = os.path.join(out_folder, out_name)

        sf.write(out_path, y, target_sr)

        records.append({
            "file_path": out_path,
            "label": label,
            "label_name": class_dir,
            "generator": folder_name,
            "duration_sec": round(len(y) / target_sr, 2),
        })
      except Exception as e:
        print(f"Skipped {src_path}: {e}")

  df = pd.DataFrame(records)
  csv_path = os.path.join(clean_dir, "metadata.csv")
  df.to_csv(csv_path, index=False)

  print("=== Cleaning Done ===")
  print(f"Duplicates removed : {duplicates_count}")
  print(f"Too short removed  : {short_count}")
  print(f"Final clean count  : {len(df)}")
  if not df.empty:
    print("\nClass distribution (1=real, 0=fake):")
    print(df["label"].value_counts())
    print("\nTop generators:")
    print(df["generator"].value_counts())

  if drive_save_dir:
    os.makedirs(drive_save_dir, exist_ok=True)
    shutil.copy2(csv_path, os.path.join(drive_save_dir, "metadata.csv"))
    print("Copied metadata.csv to:", os.path.join(drive_save_dir, "metadata.csv"))

  return df


if __name__ == "__main__":
  parser = argparse.ArgumentParser(
      description="Prepare and clean audio deepfake dataset."
  )
  parser.add_argument("--clean-dir", default="/content/clean_audio")
  parser.add_argument("--target-sr", type=int, default=16000)
  parser.add_argument("--min-sec", type=float, default=0.5)
  parser.add_argument("--max-sec", type=float, default=8.0)
  parser.add_argument("--top-db", type=int, default=25)
  parser.add_argument("--drive-save-dir", default=None)
  args = parser.parse_args()

  prepare_dataset(
      clean_dir=args.clean_dir,
      target_sr=args.target_sr,
      min_sec=args.min_sec,
      max_sec=args.max_sec,
      top_db=args.top_db,
      drive_save_dir=args.drive_save_dir,
  )[cite: 1, 3, 4, 5, 6]