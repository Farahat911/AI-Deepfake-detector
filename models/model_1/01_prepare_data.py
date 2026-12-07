from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
from pathlib import Path
import tarfile
import zipfile
import kagglehub
import pandas as pd
from PIL import Image

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUT_DIR = PROJECT_ROOT / "data" / "merged_dataset"
OUT_DIR.mkdir(parents=True, exist_ok=True)
WORKERS = 8
SEED = 42

# الـ train من الـ train الأصلي بس (الـ real والـ fake فيه بنفس الضغط => مفيش shortcut).
# الـ val والـ test فيهم نوعين:
#   iid   = من الـ train الأصلي (بيقيس التمييز الحقيقي)
#   shift = من الـ test الأصلي (real بمصدر/ضغط مختلف => بيقيس المتانة)
DD_TRAIN_PER_CLASS = 12000
DD_VAL_IID_PER_CLASS = 2000
DD_VAL_SHIFT_PER_CLASS = 2000
DD_TEST_IID_PER_CLASS = 2000
DD_TEST_SHIFT_PER_CLASS = 3000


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
            if arch.is_file() and label_name.split("-")[0].lower() in arch.name.lower():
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
            fmt = (im.format or "").upper()
            # أول قيمة في جدول الـ quantization: كل ما قلّت = جودة JPEG أعلى
            q0 = -1
            quant = getattr(im, "quantization", None)
            if fmt == "JPEG" and quant:
                q0 = int(quant[0][0])
            im.load()
            w, h = im.size
            if w <= 0 or h <= 0:
                return "corrupted", None
        out = dict(row_dict)
        out["width"] = w
        out["height"] = h
        out["img_format"] = fmt
        out["jpeg_q0"] = q0
        out["file_size_kb"] = round(p.stat().st_size / 1024, 1)
        out["img_md5"] = compute_md5(p)
        return "ok", out
    except Exception:
        return "corrupted", None


def clean_split_df(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    extra_cols = ["width", "height", "img_format", "jpeg_q0", "file_size_kb", "img_md5"]
    if len(df) == 0:
        print(f"\n=== {split_name.upper()} ===\nالنهائي: 0")
        return pd.DataFrame(columns=list(df.columns) + extra_cols)

    initial = len(df)
    missing = corrupted = duplicates = 0
    seen_local: set[str] = set()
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
                if h in seen_local:
                    duplicates += 1
                else:
                    seen_local.add(h)
                    valid_rows.append(item)

    clean_df = pd.DataFrame(valid_rows)
    print(f"\n=== {split_name.upper()} ===")
    print(
        f"قبل الفحص: {initial} | مفقود: {missing} | تالف: {corrupted} | "
        f"مكرر داخلي: {duplicates} | النهائي: {len(clean_df)}"
    )
    if len(clean_df) > 0:
        print(clean_df.groupby(["source", "label"]).size())
    return clean_df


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
                "source": "dd-test-pool" if orig_split == "test" else "dd-train-pool",
                "orig_split": orig_split,
                "ext": p.suffix.lower(),
            })
    return pd.DataFrame(rows)


def balanced_sample_per_class(
    df: pd.DataFrame, n_per_class: int, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """يرجّع (sampled, remaining) بدون أي تداخل. الـ index الأصلي محفوظ قبل الـ drop."""
    parts = []
    for lab in ("real", "fake"):
        pool = df[df["label"] == lab]
        n = min(n_per_class, len(pool))
        if n > 0:
            parts.append(pool.sample(n=n, random_state=seed))
    if not parts:
        return df.iloc[0:0].copy(), df.copy()
    sampled = pd.concat(parts)
    remaining = df.drop(index=sampled.index)
    return sampled.reset_index(drop=True), remaining


def report_shift(dfs: dict[str, pd.DataFrame]) -> None:
    """يقارن real/fake جوه كل split، ويقارن كل فئة بين train و val/test."""
    frames = [d.assign(split=n) for n, d in dfs.items() if len(d) > 0]
    if not frames:
        return
    a = pd.concat(frames, ignore_index=True)
    a["not_256_pct"] = ((a["width"] != 256) | (a["height"] != 256)).astype(float) * 100
    a["non_jpeg_pct"] = (a["img_format"] != "JPEG").astype(float) * 100

    summary = a.groupby(["split", "label"]).agg(
        n=("img_md5", "size"),
        kb_p10=("file_size_kb", lambda s: s.quantile(0.10)),
        kb_med=("file_size_kb", "median"),
        kb_p90=("file_size_kb", lambda s: s.quantile(0.90)),
        jpeg_q0_med=("jpeg_q0", "median"),
        not_256_pct=("not_256_pct", "mean"),
        non_jpeg_pct=("non_jpeg_pct", "mean"),
    ).round(1)

    print("\n=========== ملخص التوزيع لكل split/label ===========")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(summary)

    idx = summary.index
    print("\n--- تحذيرات ---")
    warned = False

    for split in dict.fromkeys(i[0] for i in idx):
        if (split, "real") in idx and (split, "fake") in idx:
            r, f = summary.loc[(split, "real")], summary.loc[(split, "fake")]
            ratio = r["kb_med"] / max(f["kb_med"], 1e-6)
            if ratio < 0.75 or ratio > 1.33:
                warned = True
                print(f"⚠️ [{split}] حجم الملف بيفرّق real عن fake (نسبة الميديان {ratio:.2f}) "
                      f"{'(متوقع: مجموعة shift)' if 'shift' in split else '← خطر: shortcut في الداتا'}")
            if abs(r["jpeg_q0_med"] - f["jpeg_q0_med"]) >= 2:
                warned = True
                print(f"⚠️ [{split}] جودة JPEG مختلفة بين real وfake "
                      f"({r['jpeg_q0_med']} vs {f['jpeg_q0_med']}) "
                      f"{'(متوقع: مجموعة shift)' if 'shift' in split else '← خطر: shortcut في الداتا'}")

    for label in ("real", "fake"):
        if ("train", label) not in idx:
            continue
        base = summary.loc[("train", label)]
        for split in [x for x in dict.fromkeys(i[0] for i in idx) if x != "train"]:
            if (split, label) in idx:
                cur = summary.loc[(split, label)]
                ratio = cur["kb_med"] / max(base["kb_med"], 1e-6)
                if ratio < 0.75 or ratio > 1.33:
                    warned = True
                    print(f"⚠️ فئة {label}: حجم الملف في {split} مختلف عن train (نسبة {ratio:.2f})")
    if not warned:
        print("لا توجد تحذيرات.")


def drop_seen(df: pd.DataFrame, used: set) -> pd.DataFrame:
    out = df[~df["img_md5"].isin(used)].reset_index(drop=True)
    used |= set(out["img_md5"])
    return out


def main():
    dd_path = resolve_dataset_dir(
        RAW_DIR / "deepdetect-2025",
        "ayushmandatta1/deepdetect-2025",
        "deepdetect-2025",
    )

    dd_df = load_deepdetect(dd_path)
    print(f"\nإجمالي الصور المقروءة -> DeepDetect-2025: {len(dd_df)}")
    print(dd_df.groupby(["orig_split", "label"]).size())

    train_pool = dd_df[dd_df["orig_split"] != "test"]
    test_pool = dd_df[dd_df["orig_split"] == "test"]
    if len(test_pool) < 1000 or len(train_pool) == 0:
        raise RuntimeError("الـ split الأصلي (train/test) مش موجود بشكل كافي في الداتا.")

    # iid: من الـ train الأصلي
    tr, rem = balanced_sample_per_class(train_pool, DD_TRAIN_PER_CLASS)
    val_iid, rem = balanced_sample_per_class(rem, DD_VAL_IID_PER_CLASS)
    test_iid, _ = balanced_sample_per_class(rem, DD_TEST_IID_PER_CLASS)
    # shift: من الـ test الأصلي
    val_shift, rem = balanced_sample_per_class(test_pool, DD_VAL_SHIFT_PER_CLASS)
    test_shift, _ = balanced_sample_per_class(rem, DD_TEST_SHIFT_PER_CLASS)

    def shuf(d: pd.DataFrame) -> pd.DataFrame:
        return d.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    raw = {
        "train": shuf(tr),
        "val_iid": shuf(val_iid),
        "val_shift": shuf(val_shift),
        "test": shuf(pd.concat([test_iid, test_shift], ignore_index=True)),
    }

    path_sets = {k: set(v["filepath"]) for k, v in raw.items()}
    print("\nتداخل المسارات:", {f"{a}∩{b}": len(path_sets[a] & path_sets[b])
                                for a, b in itertools.combinations(path_sets, 2)})

    clean = {k: clean_split_df(v, k) for k, v in raw.items()}

    # منع التسريب بالمحتوى (md5): train أولًا، وبعدين كل split بيتنضف من اللي قبله
    used = set(clean["train"]["img_md5"])
    for k in ("val_iid", "val_shift", "test"):
        clean[k] = drop_seen(clean[k], used)

    print("\nبعد منع التسريب ->", {k: len(v) for k, v in clean.items()})
    hs = {k: set(v["img_md5"]) for k, v in clean.items()}
    print("تداخل المحتوى (md5):", {f"{a}∩{b}": len(hs[a] & hs[b])
                                  for a, b in itertools.combinations(hs, 2)})

    test_df = clean["test"]
    report_shift({
        "train": clean["train"],
        "val_iid": clean["val_iid"],
        "val_shift": clean["val_shift"],
        "test_iid": test_df[test_df["source"] == "dd-train-pool"],
        "test_shift": test_df[test_df["source"] == "dd-test-pool"],
    })

    clean["train"].to_csv(OUT_DIR / "merged_train.csv", index=False)
    clean["val_iid"].to_csv(OUT_DIR / "merged_val.csv", index=False)
    clean["val_shift"].to_csv(OUT_DIR / "merged_val_shift.csv", index=False)
    clean["test"].to_csv(OUT_DIR / "merged_test.csv", index=False)
    print(f"\n✅ تم حفظ الملفات النظيفة بنجاح في: {OUT_DIR}")


if __name__ == "__main__":
    main()
