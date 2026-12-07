import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix)

from clean_data import sample_frames
from train import (DEFAULT_PREDICT_THR, FRAMES_DIR, OUT_DIR, aggregate_probs,
                   build_model, get_device, make_tf, split_by_video,
                   video_scores)

PREDICT_FRAMES = 20


def resolve_weights_path(out_dir=OUT_DIR):
    out = Path(out_dir)
    p1 = out / "model.pt"
    p2 = out / "deepfake_model.pt"
    if p1.exists():
        return p1
    if p2.exists():
        return p2
    raise SystemExit(f"Weights file not found in {out.resolve()} (expected model.pt or deepfake_model.pt)")


def save_confusion_matrix(cm, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["REAL", "FAKE"])
    ax.set_yticklabels(["REAL", "FAKE"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=16,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def evaluate_dataset(frames_dir=FRAMES_DIR, out_dir=OUT_DIR):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    ck = torch.load(resolve_weights_path(out_dir), map_location=device)
    model = build_model().to(device)
    model.load_state_dict(ck["model"])

    split = split_by_video(frames_dir)
    eval_items = split["test"] or split["val"]
    if not eval_items:
        raise SystemExit("No test/val data found.")

    name = "test" if split["test"] else "val"
    thr = float(ck.get("thr", DEFAULT_PREDICT_THR))
    sc, yt = video_scores(model, eval_items, device)
    pred = (sc >= thr).astype(int)
    cm = confusion_matrix(yt, pred, labels=[0, 1])
    save_confusion_matrix(cm, out / "confusion_matrix.png", f"Confusion matrix ({name}, video level)")

    report = (
        f"Evaluation set: {name} ({len(yt)} videos)\n"
        f"Threshold: {thr:.2f}\n"
        f"Accuracy: {accuracy_score(yt, pred):.4f}\n"
        f"Balanced accuracy: {balanced_accuracy_score(yt, pred):.4f}\n\n"
        f"Confusion matrix (rows = true REAL,FAKE | cols = predicted REAL,FAKE):\n{cm}\n\n"
        f"{classification_report(yt, pred, target_names=['REAL', 'FAKE'], zero_division=0)}"
    )
    (out / "report.txt").write_text(report, encoding="utf-8")
    print("\n" + report)
    print("Saved to:", out.resolve())


def predict_video(video_path, out_dir=OUT_DIR, custom_thr=None):
    device = get_device()
    ck = torch.load(resolve_weights_path(out_dir), map_location=device)
    model = build_model().to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    frames = sample_frames(video_path, PREDICT_FRAMES)
    if not frames:
        raise SystemExit("Could not read frames from this video.")

    tf = make_tf(False)
    x = torch.stack([tf(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))) for f in frames]).to(device)
    with torch.no_grad():
        p = torch.sigmoid(model(x).squeeze(1)).cpu().numpy()

    blended, mean_p, topk_p, max_p = aggregate_probs(p)
    thr = float(custom_thr) if custom_thr is not None else DEFAULT_PREDICT_THR

    print("per-frame FAKE prob:", np.round(p, 2).tolist())
    print(f"mean: {mean_p:.3f} | top-25% mean: {topk_p:.3f} | max: {max_p:.3f}")
    print(f"video FAKE score: {blended:.3f} (threshold {thr:.2f})")
    print("VERDICT:", "FAKE" if blended >= thr else "REAL")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="optional video path to predict")
    ap.add_argument("--thr", type=float, default=None, help="optional threshold override")
    args = ap.parse_args()
    if args.video:
        predict_video(args.video, OUT_DIR, args.thr)
    else:
        evaluate_dataset(FRAMES_DIR, OUT_DIR)