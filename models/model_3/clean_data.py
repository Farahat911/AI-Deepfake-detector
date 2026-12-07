from pathlib import Path

import cv2
import numpy as np

from train import DATA_DIR, FRAMES_DIR, FRAMES_PER_VIDEO

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
FAKE_WORDS = ("fake", "manipulat", "synthe", "generated")
REAL_WORDS = ("real", "original", "authentic", "genuine", "pristine")

_FACE_PRIMARY = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
_FACE_ALT = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")


def center_crop_fallback(frame, ratio=0.75):
    h, w = frame.shape[:2]
    ch, cw = int(h * ratio), int(w * ratio)
    y0 = max((h - ch) // 2, 0)
    x0 = max((w - cw) // 2, 0)
    return frame[y0:y0 + ch, x0:x0 + cw]


def crop_face(frame):
    if frame is None or frame.size == 0:
        return frame
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    faces = _FACE_PRIMARY.detectMultiScale(gray, 1.15, 4, minSize=(45, 45))
    if len(faces) == 0 and not _FACE_ALT.empty():
        faces = _FACE_ALT.detectMultiScale(gray, 1.1, 3, minSize=(40, 40))

    if len(faces) == 0:
        return center_crop_fallback(frame)

    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    m = int(0.25 * max(w, h))
    x0, y0 = max(x - m, 0), max(y - m, 0)
    x1, y1 = min(x + w + m, frame.shape[1]), min(y + h + m, frame.shape[0])
    crop = frame[y0:y1, x0:x1]
    return crop if crop.size > 0 else center_crop_fallback(frame)


def sample_frames(video_path, n=FRAMES_PER_VIDEO):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    if total > 0:
        indices = np.linspace(0, total - 1, min(n + 2, total + 2))[1:-1].astype(int)
        if len(indices) == 0:
            indices = np.linspace(0, total - 1, min(n, total)).astype(int)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                frames.append(crop_face(frame))
    else:
        while len(frames) < n:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames.append(crop_face(frame))
    cap.release()
    return frames


def label_from_path(path, root):
    parts = [p.lower() for p in path.relative_to(root).parts[:-1]] + [path.stem.lower()]
    text = "/".join(parts)
    if any(w in text for w in FAKE_WORDS):
        return "FAKE"
    if any(w in text for w in REAL_WORDS):
        return "REAL"
    return None


def clean_and_extract(data_dir=DATA_DIR, frames_dir=FRAMES_DIR):
    root, out = Path(data_dir), Path(frames_dir)
    if not root.exists():
        raise SystemExit(f"DATA_DIR not found: {root}")
    videos = sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXT)
    by_label = {"REAL": [], "FAKE": []}
    unknown = 0
    for v in videos:
        lab = label_from_path(v, root)
        if lab:
            by_label[lab].append(v)
        else:
            unknown += 1
    print(f"Found videos -> REAL: {len(by_label['REAL'])} | FAKE: {len(by_label['FAKE'])} | unlabeled (skipped): {unknown}")
    if not by_label["REAL"] or not by_label["FAKE"]:
        raise SystemExit("Could not find both classes. Put videos inside D:\\train\\real and D:\\train\\fake.")

    for lab, vids in by_label.items():
        (out / lab).mkdir(parents=True, exist_ok=True)
        for i, v in enumerate(vids, 1):
            key = f"{v.parent.name}_{v.stem}".replace(" ", "_")
            if (out / lab / f"{key}__f00.jpg").exists():
                continue
            for j, fr in enumerate(sample_frames(v, FRAMES_PER_VIDEO)):
                cv2.imwrite(str(out / lab / f"{key}__f{j:02d}.jpg"), fr)
            if i % 50 == 0 or i == len(vids):
                print(f"  {lab}: {i}/{len(vids)}")
    print("Frames ready ->", out.resolve())


if __name__ == "__main__":
    clean_and_extract()