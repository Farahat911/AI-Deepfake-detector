import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

# ============================== CONFIG (from model) =============================
DATA_DIR = r"D:\train"
FRAMES_DIR = "frames"
OUT_DIR = "results"
EPOCHS = 12
BATCH = 32
LR = 1e-4
FRAMES_PER_VIDEO = 8
PREDICT_FRAMES = 20
DEFAULT_PREDICT_THR = 0.85
FAKE_BOOST = 1.25
# ==============================================================================

IMG = 224
SEED = 42
LABELS = {"REAL": 0, "FAKE": 1}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class FrameSet(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y, _ = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), torch.tensor(y, dtype=torch.float32), i


def split_by_video(frames_dir=FRAMES_DIR):
    vids = {"REAL": {}, "FAKE": {}}
    for lab in vids:
        for p in sorted((Path(frames_dir) / lab).glob("*.jpg")):
            vids[lab].setdefault(p.stem.rsplit("__f", 1)[0], []).append(p)
    rng = random.Random(SEED)
    split = {"train": [], "val": [], "test": []}
    for lab, d in vids.items():
        keys = sorted(d)
        rng.shuffle(keys)
        n = len(keys)
        n_val = max(1, round(0.15 * n)) if n >= 3 else 0
        n_test = max(1, round(0.15 * n)) if n >= 3 else 0
        parts = {"val": keys[:n_val], "test": keys[n_val:n_val + n_test], "train": keys[n_val + n_test:]}
        for s, ks in parts.items():
            for k in ks:
                for p in d[k]:
                    split[s].append((p, LABELS[lab], f"{lab}/{k}"))
    return split


def make_tf(train_mode):
    base = [transforms.Resize((IMG, IMG))]
    if train_mode:
        base += [
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
            transforms.RandomRotation(8),
        ]
    tf_list = base + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    if train_mode:
        tf_list.append(transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)))
    return transforms.Compose(tf_list)


def build_model():
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    return m


def aggregate_probs(probs):
    arr = np.asarray(probs, dtype=np.float32)
    mean_p = float(arr.mean())
    top_k = max(1, int(np.ceil(0.25 * len(arr))))
    topk_p = float(np.sort(arr)[-top_k:].mean())
    max_p = float(arr.max())
    blended = 0.30 * mean_p + 0.50 * topk_p + 0.20 * max_p
    return blended, mean_p, topk_p, max_p


@torch.no_grad()
def video_scores(model, items, device, bs=32):
    model.eval()
    dl = DataLoader(FrameSet(items, make_tf(False)), batch_size=bs, num_workers=0)
    probs = {}
    for x, _, idx in dl:
        p = torch.sigmoid(model(x.to(device)).squeeze(1)).cpu().numpy()
        for pi, ii in zip(p, idx.numpy()):
            probs.setdefault(items[ii][2], []).append(float(pi))
    labels = {it[2]: it[1] for it in items}
    keys = sorted(probs)
    scores = np.array([aggregate_probs(probs[k])[0] for k in keys])
    return scores, np.array([labels[k] for k in keys])


def best_threshold(scores, y):
    best_t, best = DEFAULT_PREDICT_THR, -1.0
    for t in np.linspace(0.25, 0.90, 66):
        b = balanced_accuracy_score(y, (scores >= t).astype(int))
        if b > best:
            best, best_t = b, t
    return float(best_t), float(best)


def train_model(frames_dir=FRAMES_DIR, out_dir=OUT_DIR):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / "model.pt"
    device = get_device()
    print("Device:", device)

    split = split_by_video(frames_dir)
    for s, it in split.items():
        print(f"{s}: {len(it)} frames / {len({x[2] for x in it})} videos")

    tr = split["train"]
    if not tr:
        raise SystemExit("No training frames found. Run clean_data.py first.")

    ys = np.array([x[1] for x in tr])
    w_fake = (0.5 / max(ys.sum(), 1)) * FAKE_BOOST
    w_real = 0.5 / max((ys == 0).sum(), 1)
    w = np.where(ys == 1, w_fake, w_real)
    sampler = WeightedRandomSampler(w, num_samples=len(tr), replacement=True)
    dl = DataLoader(FrameSet(tr, make_tf(True)), batch_size=BATCH, sampler=sampler, num_workers=0)

    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-6)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([FAKE_BOOST], device=device))
    best = -1.0

    for ep in range(1, EPOCHS + 1):
        model.train()
        tot = 0.0
        for x, y, _ in dl:
            x, y = x.to(device), y.to(device)
            y_smooth = y * 0.94 + 0.03
            opt.zero_grad()
            loss = lossf(model(x).squeeze(1), y_smooth)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
        sched.step()
        msg = f"epoch {ep}/{EPOCHS} | loss {tot / len(tr):.4f}"
        if split["val"]:
            sc, yv = video_scores(model, split["val"], device)
            thr, bacc = best_threshold(sc, yv)
            msg += f" | val video bal-acc {bacc:.3f} (thr {thr:.2f})"
            if bacc > best:
                best = bacc
                torch.save({"model": model.state_dict(), "thr": thr, "img": IMG}, model_path)
        else:
            torch.save({"model": model.state_dict(), "thr": DEFAULT_PREDICT_THR, "img": IMG}, model_path)
        print(msg)

    print("Saved model ->", model_path.resolve())


if __name__ == "__main__":
    train_model()