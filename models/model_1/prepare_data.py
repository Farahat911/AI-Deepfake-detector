from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import tarfile
import zipfile
import kagglehub
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUT_DIR = PROJECT_ROOT / "data" / "merged_dataset"
OUT_DIR.mkdir(parents=True, exist_ok=True)
WORKERS = 8


def extract_if_archive(folder: Path) -> None:
    if not folder.exists():
        return
    for item in list(folder.iterdir()):
        if not item.is_file():
            continue
        name_lower = item.name.lower()
        try:
            if name_lower.endswith(".zip"):
                print(f"جاري فك ضغط {item.name} داخل {folder}...")
                with zipfile.ZipFile(item, "r") as zf:
                    zf.extractall(folder)
            elif name_lower.endswith((".tar.gz", ".tgz", ".tar")):
                print(f"جاري فك ضغط {item.name} داخل {folder}...")
                with tarfile.open(item, "r:*") as tf:
                    tf.extractall(folder)
        except Exception as e:
            print(f"⚠️ تعذر فك ضغط {item.name}: {e}")


def has_images(folder: Path) -> bool:
    if not folder.exists():
        return False
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            return True
    return False


def resolve_dataset_dir(local_folder: Path, kaggle_handle: str, label_name: str) -> Path:
    local_folder.mkdir(parents=True, exist_ok=True)
    extract_if_archive(local_folder)

    for search_dir in [RAW_DIR, Path.home() / "Downloads"]:
        if not search_dir.exists():
            continue
        for arch in search_dir.glob("*"):
            if arch.is_file() and label_name.split("-")[0] in arch.name.lower():
                if arch.suffix.lower() == ".zip":
                    print(f"تم العثور على أرشيف {arch.name}، جاري فكه في {local_folder}...")
                    with zipfile.ZipFile(arch, "r") as zf:
                        zf.extractall(local_folder)
                    break

    if has_images(local_folder):
        print(f"✅ استخدام {label_name} المحلي من: {local_folder}")
        return local_folder

    print(f"جاري تحميل/تحديد مسار {label_name} عبر kagglehub...")
    return Path(kagglehub.dataset_download(kaggle_handle))


def compute_md5(file_path: Path) -> str:
    h = hashlib.md5()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(131072), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_single_row(row_dict: dict) -> tuple[str, dict | None]:
    p = Path(str(row_dict["filepath"]))
    if not p.exists() or not p.is_file():
        return "missing", None
    try:
        with Image.open(p) as im:
            im.load()
            w, h = im.size
            if w <= 0 or h <= 0:
                return "corrupted", None
        img_hash = compute_md5(p)
        out = dict(row_dict)
        out["width"] = w
        out["height"] = h
        out["img_md5"] = img_hash
        return "ok", out
    except Exception:
        return "corrupted", None


def clean_dataframe(df: pd.DataFrame, seen_hashes: set[str], split_name: str) -> pd.DataFrame:
    initial = len(df)
    missing = 0
    corrupted = 0
    duplicates = 0
    valid_rows = []

    records = df.to_dict("records")
    processed = 0

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for status, item in ex.map(inspect_single_row, records, chunksize=64):
            processed += 1
            if processed % 25000 == 0 or processed == initial:
                print(f"[{split_name.upper()}] تم فحص {processed}/{initial}...")

            if status == "missing":
                missing += 1
            elif status == "corrupted":
                corrupted += 1
            elif item is not None:
                h = item["img_md5"]
                if h in seen_hashes:
                    duplicates += 1
                else:
                    seen_hashes.add(h)
                    valid_rows.append(item)

    clean_df = pd.DataFrame(valid_rows)
    print(f"\n=== {split_name.upper()} ===")
    print(
        f"قبل الفحص: {initial} | مفقود: {missing} | تالف: {corrupted} | "
        f"مكرر/مسرب: {duplicates} | النهائي: {len(clean_df)}"
    )
    if len(clean_df) > 0:
        print(clean_df.groupby(["source", "label"]).size())
    return clean_df


def load_cifake(cifake_root: Path) -> pd.DataFrame:
    rows = []
    for p in cifake_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            parts_lower = [x.lower() for x in p.parts]
            if "fake" in parts_lower:
                label = "fake"
            elif "real" in parts_lower:
                label = "real"
            else:
                continue
            split = "test" if "test" in parts_lower else "train"
            rows.append({
                "filepath": str(p.resolve()),
                "label": label,
                "target": 1 if label == "fake" else 0,
                "source": "cifake",
                "orig_split": split,
            })
    return pd.DataFrame(rows)


def load_deepdetect(dd_root: Path) -> pd.DataFrame:
    rows = []
    for p in dd_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            parts_lower = [x.lower() for x in p.relative_to(dd_root).parts[:-1]]
            fname_lower = p.stem.lower()
            if "real" in parts_lower or fname_lower.startswith("real"):
                label = "real"
            elif "fake" in parts_lower or fname_lower.startswith("fake"):
                label = "fake"
            else:
                continue
            orig_split = next(
                (x for x in parts_lower if x in {"train", "val", "validation", "test"}),
                "train",
            )
            rows.append({
                "filepath": str(p.resolve()),
                "label": label,
                "target": 1 if label == "fake" else 0,
                "source": "deepdetect-2025",
                "orig_split": orig_split,
            })
    return pd.DataFrame(rows)


def balanced_sample_per_class(df: pd.DataFrame, n_per_class: int, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    real_pool = df[df["label"] == "real"]
    fake_pool = df[df["label"] == "fake"]
    n_real = min(n_per_class, len(real_pool))
    n_fake = min(n_per_class, len(fake_pool))
    sampled = pd.concat([
        real_pool.sample(n=n_real, random_state=seed),
        fake_pool.sample(n=n_fake, random_state=seed),
    ], ignore_index=True)
    remaining = df.drop(sampled.index, errors="ignore")
    return sampled, remaining


def main():
    cifake_path = resolve_dataset_dir(
        RAW_DIR / "cifake",
        "birdy654/cifake-real-and-ai-generated-synthetic-images",
        "CIFAKE",
    )
    dd_path = resolve_dataset_dir(
        RAW_DIR / "deepdetect-2025",
        "ayushmandatta1/deepdetect-2025",
        "deepdetect-2025",
    )

    cifake_df = load_cifake(cifake_path)
    dd_df = load_deepdetect(dd_path)
    print(f"\nإجمالي الصور المقروءة -> CIFAKE: {len(cifake_df)} | DeepDetect-2025: {len(dd_df)}")

    cifake_orig_train = cifake_df[cifake_df["orig_split"] == "train"]
    if len(cifake_orig_train) == 0:
        cifake_orig_train = cifake_df

    cifake_train, cifake_val = train_test_split(
        cifake_orig_train, test_size=0.1, stratify=cifake_orig_train["target"], random_state=42
    )
    cifake_test = cifake_df[cifake_df["orig_split"] == "test"]
    if len(cifake_test) == 0:
        cifake_train, cifake_test = train_test_split(
            cifake_train, test_size=0.15, stratify=cifake_train["target"], random_state=42
        )

    dd_test_pool = dd_df[dd_df["orig_split"] == "test"]
    dd_train_pool = dd_df[dd_df["orig_split"] != "test"]
    if len(dd_train_pool) == 0:
        dd_train_pool = dd_df

    dd_train, dd_rem = balanced_sample_per_class(dd_train_pool, n_per_class=10000, seed=42)
    dd_val, _ = balanced_sample_per_class(dd_rem, n_per_class=2000, seed=42)
    dd_test, _ = balanced_sample_per_class(
        dd_test_pool if len(dd_test_pool) >= 100 else dd_rem, n_per_class=3000, seed=42
    )

    raw_train = pd.concat([cifake_train, dd_train], ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
    raw_val = pd.concat([cifake_val, dd_val], ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
    raw_test = pd.concat([cifake_test, dd_test], ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)

    seen_hashes: set[str] = set()
    clean_train = clean_dataframe(raw_train, seen_hashes, "train")
    clean_val = clean_dataframe(raw_val, seen_hashes, "val")
    clean_test = clean_dataframe(raw_test, seen_hashes, "test")

    clean_train.to_csv(OUT_DIR / "merged_train.csv", index=False)
    clean_val.to_csv(OUT_DIR / "merged_val.csv", index=False)
    clean_test.to_csv(OUT_DIR / "merged_test.csv", index=False)
    print(f"\n✅ تم حفظ الملفات النظيفة بنجاح في: {OUT_DIR}")


if __name__ == "__main__":
    main()