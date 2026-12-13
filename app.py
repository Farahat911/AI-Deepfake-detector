# -*- coding: utf-8 -*-
"""AI Deepfake Detector – modern Gradio interface for image, audio and video."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time

import cv2
import gradio as gr
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

import ui

# ---------------------------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------------------------
PROJECT_NAME = ui.PROJECT_NAME
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_1_PATH = os.path.join(BASE_DIR, "models", "model_1", "best_resnet50_dd_only.pt")
MODEL_2_DIR = os.path.join(BASE_DIR, "models", "model_2")
MODEL_2_SCRIPT = os.path.join(MODEL_2_DIR, "predict.py")
MODEL_3_PATH = os.path.join(BASE_DIR, "models", "model_3", "model.pt")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_mean = [0.485, 0.456, 0.406]
_std = [0.229, 0.224, 0.225]

_model_1: nn.Module | None = None
_model_3: nn.Module | None = None
_model_3_meta = {"thr": 0.85, "img": 224, "tf": None}


def make_transform(size: int = 224):
    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=_mean, std=_std),
        ]
    )


_img_transform = make_transform(224)


# ---------------------------------------------------------------------------
# Model loading and inference helpers
# ---------------------------------------------------------------------------
def load_pytorch_model(model_path: str):
    """Load a checkpoint and return (model, metadata)."""
    meta = {"thr": 0.85, "img": 224}
    ckpt = torch.load(model_path, map_location=DEVICE, weights_only=False)

    if isinstance(ckpt, nn.Module):
        model = ckpt
    elif isinstance(ckpt, dict) and isinstance(ckpt.get("model"), dict):
        meta["thr"] = float(ckpt.get("thr", 0.85))
        img_v = ckpt.get("img", 224)
        meta["img"] = int(img_v) if isinstance(img_v, int) else 224
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
        model.load_state_dict(ckpt["model"], strict=False)
    else:
        sd = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        is_res50 = (
            any(k.startswith(("layer1.", "conv1.")) for k in sd.keys())
            if isinstance(sd, dict)
            else False
        )
        if is_res50:
            model = models.resnet50(weights=None)
            out_f = 1
            for key, value in sd.items():
                if key.startswith("fc.weight"):
                    out_f = value.shape[0]
            model.fc = nn.Linear(model.fc.in_features, out_f)
        else:
            model = models.efficientnet_b0(weights=None)
            out_f = 1
            for key, value in sd.items():
                if "classifier" in key and "weight" in key:
                    out_f = value.shape[0]
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, out_f)
        model.load_state_dict(sd, strict=False)

    model.to(DEVICE)
    model.eval()
    return model, meta


def interpret_output(output):
    if output.shape[-1] == 1:
        is_fake = torch.sigmoid(output).item() >= 0.5
    else:
        pred = torch.softmax(output, dim=1).argmax(dim=1)
        is_fake = pred.item() == 1
    return "Fake" if is_fake else "Real"


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------
def predict_image(file):
    if file is None:
        return ui.empty_result("image")

    started = time.perf_counter()
    global _model_1
    try:
        if _model_1 is None:
            _model_1, _ = load_pytorch_model(MODEL_1_PATH)

        image = Image.open(file).convert("RGB")
        tensor = _img_transform(image).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            output = _model_1(tensor)

        label = interpret_output(output)
        elapsed = time.perf_counter() - started
        return ui.build_result(
            "image",
            label,
            elapsed,
            "ResNet-50 · عتبة 0.50",
        )
    except Exception as exc:  # noqa: BLE001 - show the model error in the UI
        return ui.error_result("Image model error", str(exc))


def predict_video(file):
    if file is None:
        return ui.empty_result("video")

    started = time.perf_counter()
    global _model_3, _model_3_meta
    try:
        if _model_3 is None:
            _model_3, _model_3_meta = load_pytorch_model(MODEL_3_PATH)
            _model_3_meta["tf"] = make_transform(_model_3_meta.get("img", 224))

        tf = _model_3_meta.get("tf") or _img_transform
        threshold = float(_model_3_meta.get("thr", 0.85))

        cap = cv2.VideoCapture(str(file))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        sample_count = min(20, max(1, total_frames)) if total_frames > 0 else 20
        step = max(1, total_frames // sample_count) if total_frames > 0 else 1

        fake_probs: list[float] = []
        frame_idx = 0
        while cap.isOpened() and len(fake_probs) < sample_count:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                tensor = tf(Image.fromarray(rgb)).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    output = _model_3(tensor)
                    if output.shape[-1] == 1:
                        prob = torch.sigmoid(output).item()
                    else:
                        prob = torch.softmax(output, dim=1)[0, 1].item()
                    fake_probs.append(prob)
            frame_idx += 1
        cap.release()

        if not fake_probs:
            return ui.error_result("Could not read video frames", "The uploaded file contains no readable frames.")

        arr = np.sort(np.array(fake_probs))
        top25 = float(arr[int(0.75 * len(arr)):].mean())
        avg_prob = float(0.30 * arr.mean() + 0.50 * top25 + 0.20 * arr.max())
        is_fake = avg_prob >= threshold
        label = "Fake" if is_fake else "Real"
        elapsed = time.perf_counter() - started
        return ui.build_result(
            "video",
            label,
            elapsed,
            f"Multi-Frame CNN · {len(fake_probs)} إطارات · عتبة {threshold:.2f}",
        )
    except Exception as exc:  # noqa: BLE001
        return ui.error_result("Video model error", str(exc))


def _parse_audio_output(stdout: str):
    data = None
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                data = json.loads(line)
                break
            except json.JSONDecodeError:
                continue

    if data:
        prediction = int(data.get("prediction", 0))
        return "Real" if prediction == 1 else "Fake"

    match = re.search(r"Result:\s*(Real|Fake)", stdout, re.IGNORECASE)
    if match:
        return match.group(1).title()
    return None


def predict_audio(file):
    if file is None:
        return ui.empty_result("audio")

    started = time.perf_counter()
    try:
        result = subprocess.run(
            [sys.executable, MODEL_2_SCRIPT, "--audio-path", str(file), "--json"],
            cwd=MODEL_2_DIR,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
        )
        if result.returncode != 0:
            return ui.error_result("Audio model error", result.stderr.strip() or "Prediction process failed.")

        label = _parse_audio_output(result.stdout)
        if label is None:
            return ui.error_result("Audio model error", result.stdout.strip() or "No result returned by the audio model.")

        elapsed = time.perf_counter() - started
        return ui.build_result(
            "audio",
            label,
            elapsed,
            "HistGradientBoosting · Audio features",
        )
    except Exception as exc:  # noqa: BLE001
        return ui.error_result("Audio model error", str(exc))


# ---------------------------------------------------------------------------
# Clear actions
# ---------------------------------------------------------------------------
def clear_image():
    return None, ui.empty_result("image")


def clear_video():
    return None, ui.empty_result("video")


def clear_audio():
    return None, ui.empty_result("audio")


# ---------------------------------------------------------------------------
# Theme and interface
# ---------------------------------------------------------------------------
THEME = gr.themes.Soft(primary_hue="cyan", secondary_hue="violet", neutral_hue="slate")

_GRADIO_MAJOR = int(gr.__version__.split(".")[0])
_BLOCKS_KWARGS = {"title": PROJECT_NAME, "fill_width": True}
_LAUNCH_KWARGS = {"show_error": True, "inbrowser": False}

if _GRADIO_MAJOR >= 6:
    _LAUNCH_KWARGS.update(theme=THEME, css=ui.CSS, head=ui.HEAD)
else:  # Gradio 4 / 5 compatibility
    _BLOCKS_KWARGS.update(theme=THEME, css=ui.CSS)


with gr.Blocks(**_BLOCKS_KWARGS) as demo:
    gr.HTML(ui.hero_html())

    with gr.Tabs(elem_id="main-tabs"):
        # ------------------------------------------------------------------
        # Detector
        # ------------------------------------------------------------------
        with gr.Tab("🔍 الفحص الذكي"):
            gr.HTML(ui.detector_head_html(), elem_id="scan-section")

            with gr.Row(elem_classes="scan-grid"):
                with gr.Column(elem_classes=["scan-card", "image-card"], min_width=280, scale=1):
                    gr.HTML(ui.scan_card_head("🖼️", "فحص الصور", "ResNet-50 مُدرَّب على صور واقعية ومزيفة", "IMAGE"))
                    i_in = gr.Image(
                        label="ارفع صورة",
                        show_label=False,
                        type="filepath",
                        sources=["upload"],
                        height=230,
                    )
                    with gr.Row(elem_classes="scan-actions"):
                        i_btn = gr.Button("افحص الصورة", elem_classes="scan-btn", scale=3)
                        i_clear = gr.Button("مسح", elem_classes="ghost-btn", scale=1)
                    i_out = gr.HTML(ui.empty_result("image"), elem_classes="result-slot")

                with gr.Column(elem_classes=["scan-card", "video-card"], min_width=280, scale=1):
                    gr.HTML(ui.scan_card_head("🎬", "فحص الفيديو", "Multi-Frame CNN يجمّع تنبؤات 20 إطارًا", "VIDEO"))
                    v_in = gr.Video(
                        label="ارفع فيديو",
                        show_label=False,
                        sources=["upload"],
                        height=230,
                    )
                    with gr.Row(elem_classes="scan-actions"):
                        v_btn = gr.Button("افحص الفيديو", elem_classes="scan-btn", scale=3)
                        v_clear = gr.Button("مسح", elem_classes="ghost-btn", scale=1)
                    v_out = gr.HTML(ui.empty_result("video"), elem_classes="result-slot")

                with gr.Column(elem_classes=["scan-card", "audio-card"], min_width=280, scale=1):
                    gr.HTML(ui.scan_card_head("🔊", "فحص الصوت", "HistGradientBoosting مع ميزات صوتية متقدمة", "AUDIO"))
                    a_in = gr.Audio(
                        label="ارفع ملفًا صوتيًا",
                        show_label=False,
                        type="filepath",
                        sources=["upload"],
                        editable=False,
                    )
                    with gr.Row(elem_classes="scan-actions"):
                        a_btn = gr.Button("افحص الصوت", elem_classes="scan-btn", scale=3)
                        a_clear = gr.Button("مسح", elem_classes="ghost-btn", scale=1)
                    a_out = gr.HTML(ui.empty_result("audio"), elem_classes="result-slot")

            gr.HTML(ui.trust_note_html())

            i_btn.click(predict_image, i_in, i_out)
            v_btn.click(predict_video, v_in, v_out)
            a_btn.click(predict_audio, a_in, a_out)

            i_clear.click(clear_image, None, [i_in, i_out])
            v_clear.click(clear_video, None, [v_in, v_out])
            a_clear.click(clear_audio, None, [a_in, a_out])

        # ------------------------------------------------------------------
        # Dashboard
        # ------------------------------------------------------------------
        with gr.Tab("📊 لوحة المشروع"):
            gr.HTML(ui.dashboard_head_html())
            gr.HTML(ui.kpis_html())
            gr.HTML(ui.overview_html())
            gr.HTML(ui.details_head_html())

            with gr.Tabs(elem_id="dashboard-tabs"):
                with gr.Tab("📈 النتائج الكاملة"):
                    gr.HTML(ui.metrics_table_html())
                    gr.HTML(ui.insights_html())
                    gr.HTML(ui.matrices_head_html())
                    with gr.Column(elem_classes="glass-card gallery-card"):
                        gr.Gallery(
                            value=ui.matrix_gallery_items(),
                            columns=4,
                            rows=1,
                            height=340,
                            object_fit="contain",
                            show_label=False,
                            container=False,
                            interactive=False,
                            elem_classes="matrix-gallery",
                        )

                with gr.Tab("🗂️ البيانات والمنهجية"):
                    gr.HTML(ui.datasets_head_html())
                    gr.HTML(ui.datasets_html())
                    gr.HTML(ui.cleaning_html())
                    gr.HTML(ui.charts_head_html())
                    with gr.Column(elem_classes="glass-card gallery-card"):
                        gr.Gallery(
                            value=ui.chart_gallery_items(),
                            columns=3,
                            rows=1,
                            height=430,
                            object_fit="contain",
                            show_label=False,
                            container=False,
                            interactive=False,
                            elem_classes="charts-gallery",
                        )

                with gr.Tab("🧠 النماذج والتقنيات"):
                    gr.HTML(ui.models_head_html())
                    gr.HTML(ui.pipelines_html())
                    gr.HTML(ui.tech_html())
                    gr.HTML(ui.structure_html())

                with gr.Tab("👥 الفريق"):
                    gr.HTML(ui.team_html())

    gr.HTML(ui.footer_html())


if __name__ == "__main__":
    demo.queue()
    demo.launch(**_LAUNCH_KWARGS)
