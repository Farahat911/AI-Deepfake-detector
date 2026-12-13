import numpy as np
import gradio as gr
import os
import sys
import subprocess
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import cv2

# project settings
PROJECT_NAME = "Deepfake detector"
TEAM_MEMBERS = [
    "Amir Elsaeed Eltoni", "Mohammed Metewlly Farahat", "Ahmed Hossam Awad",
    "Hassan Ahmed elhersh", "Aya Ahmed Adel", "Ganna Mohamed Ragab",
]
GITHUB_URL = "https://github.com/Farahat911/AI-Deepfake-detector"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_1_PATH = os.path.join(BASE_DIR, "models", "model_1", "best_resnet50_dd_only.pt")
MODEL_2_DIR = os.path.join(BASE_DIR, "models", "model_2")
MODEL_2_SCRIPT = os.path.join(MODEL_2_DIR, "predict.py")
MODEL_3_PATH = os.path.join(BASE_DIR, "models", "model_3", "model.pt")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

img_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

_model_1 = None
_model_3 = None
_model_3_thr = 0.85
_model_3_img = 224

def load_pytorch_model(model_path):
    global _model_3_thr, _model_3_img
    ckpt = torch.load(model_path, map_location=DEVICE, weights_only=False)
    if isinstance(ckpt, nn.Module):
        model = ckpt
    elif isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
        _model_3_thr = float(ckpt.get("thr", 0.85))
        img_v = ckpt.get("img", 224)
        _model_3_img = int(img_v) if isinstance(img_v, int) else 224
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
        model.load_state_dict(ckpt["model"], strict=False)
    else:
        sd = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        is_res50 = any(k.startswith(("layer1.", "conv1.")) for k in sd.keys()) if isinstance(sd, dict) else False
        if is_res50:
            model = models.resnet50(weights=None)
            out_f = 1
            for k, v in sd.items():
                if k.startswith("fc.weight"):
                    out_f = v.shape[0]
            model.fc = nn.Linear(model.fc.in_features, out_f)
        else:
            model = models.efficientnet_b0(weights=None)
            out_f = 1
            for k, v in sd.items():
                if "classifier" in k and "weight" in k:
                    out_f = v.shape[0]
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, out_f)
        model.load_state_dict(sd, strict=False)
    model.to(DEVICE)
    model.eval()
    return model

def interpret_output(output):
    if output.shape[-1] == 1:
        prob = torch.sigmoid(output).item()
        is_fake = prob >= 0.5
        conf = prob if is_fake else (1 - prob)
    else:
        probs = torch.softmax(output, dim=1)
        conf, pred = torch.max(probs, 1)
        is_fake = pred.item() == 1
        conf = conf.item()
    label = "Fake" if is_fake else "Real"
    return label, conf * 100
# prediction functions (placeholders until models are connected)

def predict_image(file): 
    global _model_1
    if file is None:
        return "Please upload an image first."
    try:
        if _model_1 is None:
            _model_1 = load_pytorch_model(MODEL_1_PATH)
        image = Image.open(file).convert("RGB")
        tensor = img_transform(image).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            output = _model_1(tensor)
        label, conf = interpret_output(output)
        return f"Result: {label}"
    except Exception as e:
        return f"Image model error: {e}"
def predict_video(file):
    global _model_3
    if file is None:
        return "Please upload a video first."
    try:
        if _model_3 is None:
            _model_3 = load_pytorch_model(MODEL_3_PATH)
        cap = cv2.VideoCapture(file)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        sample_count = min(10, max(1, total_frames))
        step = max(1, total_frames // sample_count)
        fake_probs = []
        frame_idx = 0
        while cap.isOpened() and len(fake_probs) < sample_count:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                tensor = img_transform(Image.fromarray(rgb)).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    output = _model_3(tensor)
                    prob = torch.sigmoid(output).item() if output.shape[-1] == 1 else torch.softmax(output, dim=1)[0, 1].item()
                    fake_probs.append(prob)
            frame_idx += 1
        cap.release()
        if not fake_probs:
            return "Could not read video frames."
        arr = np.sort(np.array(fake_probs))
        top25 = float(arr[int(0.75 * len(arr)):].mean())
        avg_prob = float(0.30 * arr.mean() + 0.50 * top25 + 0.20 * arr.max())
        is_fake = avg_prob >= _model_3_thr
        conf = (avg_prob if is_fake else 1 - avg_prob) * 100
        label = "Fake" if is_fake else "Real"
        return f"Result: {label}"
    except Exception as e:
        return f"Video model error: {e}"

def predict_audio(file):
    if file is None:
        return "Please upload an audio file first."
    try:
        result = subprocess.run(
            [sys.executable, MODEL_2_SCRIPT,"--audio-path", file],
            cwd=MODEL_2_DIR,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            return f"Audio model error:\n{result.stderr.strip()}"
        return result.stdout.strip() or "Audio checked successfully."
    except Exception as e:
        return f"Audio model error: {e}"

CSS = """
body, gradio-app { background: #070d24 !important; }
.gradio-container {
  background: radial-gradient(circle at 50% 0%, #1f2f6b 0%, #0b1433 45%, #070d24 100%) !important;
  direction: rtl; font-family: 'Segoe UI', Tahoma, Arial, sans-serif !important;
  max-width: 1250px !important; margin: auto !important; color: #e8eeff;
}
#cards { direction: rtl; }
main, main.fillable, .app { max-width: 1250px !important; width: 100% !important; }
.gradio-container, .gradio-container > .main, .gradio-container .contain, .gradio-container .fillable { max-width: 1250px !important; width: 100% !important; }
footer { display: none !important; }
.hero { text-align: center; padding: 28px 10px 8px; }
.badge { display: inline-block; padding: 6px 18px; border-radius: 999px;
  background: rgba(34,211,238,.12); border: 1px solid #22d3ee; color: #7fe7f5; font-size: 14px; }
.hero h1 { font-size: 52px; margin: 18px 0 6px; color: #fff; font-weight: 800; }
.hero p { color: #b9c6ee; font-size: 17px; line-height: 1.9; max-width: 720px; margin: 8px auto; }
.real { color: #34d399; font-weight: 700; } .fake { color: #f472b6; font-weight: 700; }
.card { background: linear-gradient(160deg, rgba(30,48,100,.75), rgba(14,24,60,.85)) !important;
  border: 1px solid rgba(120,160,255,.25) !important; border-radius: 22px !important;
  padding: 18px !important; box-shadow: 0 10px 40px rgba(0,0,0,.4); }
.card.mid { border-color: #22d3ee !important; box-shadow: 0 0 30px rgba(34,211,238,.3); }
.card-title { display:flex; justify-content:space-between; align-items:center; direction: rtl; }
.card-title h3 { margin:0; color:#fff; font-size:22px; }
.card-title small { color:#9fb0e0; display:block; direction:ltr; text-align:right; }
.tag { background: rgba(255,255,255,.12); padding: 3px 12px; border-radius: 8px; color:#cdd8ff; font-size:13px; }
.card .block, .card .form { background: transparent !important; border: none !important; }
.card [data-testid="file-upload"], .card .upload-container, .card .file-preview-holder, .card .wrap {
  background: rgba(20,36,82,.6) !important; color: #cfe0ff !important; }
.card .upload-container, .card button.center, .card .border {
  border: 2px dashed #5aa9ff !important; border-radius: 16px !important; }
.card textarea, .card input[type=text] { background: rgba(10,18,45,.8) !important; color: #fff !important;
  border: 1px solid rgba(120,160,255,.3) !important; border-radius: 12px !important; text-align: right; direction: rtl; }
.card label span, .card .label-wrap span { color: #9fb0e0 !important; }
.footer { text-align:center; margin: 30px 0 18px; padding: 20px; border-top: 1px solid rgba(120,160,255,.2); }
.footer-title { color:#9fb0e0; margin-bottom:10px; font-size:15px; }
.members { display:flex; gap:10px; justify-content:center; flex-wrap:wrap; margin-bottom:14px; }
.member { background: rgba(255,255,255,.08); padding:6px 16px; border-radius:999px; color:#e8eeff; }
.gh { color:#7fe7f5 !important; text-decoration:none; font-weight:700; direction:ltr; display:inline-block; }
.scan-btn { background: linear-gradient(90deg, #3b6fd8, #5a8cf0) !important; color: #fff !important;
  border: none !important; border-radius: 12px !important; font-size: 17px !important; font-weight: 700 !important; }
.scan-btn:hover { filter: brightness(1.15); }
.disclaimer { max-width: 720px; margin: 6px auto 0; padding: 14px 18px; border-radius: 12px;
  background: rgba(255,190,90,.08); border: 1px solid rgba(255,190,90,.28); color: #f1e2c6; }
.disclaimer b { display:block; color:#ffd28a; letter-spacing:.5px; margin-bottom:6px; font-size:14px; }
.disclaimer p { margin:0; font-size:13px; line-height:1.8; }
"""
def card_head(title, sub, tag):
    return f"""<div class="card-title"><span class="tag">{tag}</span>
    <div><h3>{title}</h3><small>{sub}</small></div></div>"""

with gr.Blocks(css=CSS, title=PROJECT_NAME, fill_width=True) as demo:
    gr.HTML(f"""<div class="hero">
      <span class="badge">? AI Digital Media Detector</span>
      <h1>{PROJECT_NAME}</h1>
      <p>Upload an audio file, image, or video to check immediately whether the content is
      <span class="real">real</span> or <span class="fake">fake</span>
    </div>""")

    with gr.Row(equal_height=False, elem_id="cards"):
        with gr.Column(elem_classes="card", min_width=260):
            gr.HTML(card_head("Image Upload", "JPG, PNG, WEBP", "Image"))
            i_in = gr.File(label="Click to select an image or drag and drop it here",
                           file_types=["image"], type="filepath")
            i_btn = gr.Button("Check Image", elem_classes="scan-btn")
            i_out = gr.Textbox(label="Result", interactive=False, lines=2)

        with gr.Column(elem_classes=["card", "mid"], min_width=260):
            gr.HTML(card_head("Video Upload", "MP4, WEBM, MOV", "Video"))
            v_in = gr.File(label="Click to select a video or drag and drop it here",
                           file_types=["video"], type="filepath")
            v_btn = gr.Button("Check Video", elem_classes="scan-btn")
            v_out = gr.Textbox(label="Result", interactive=False, lines=2)
        with gr.Column(elem_classes="card", min_width=260):
            gr.HTML(card_head("Audio Upload", "MP3, WAV, OGG, M4A", "Audio"))
            a_in = gr.File(label="Click to select an audio file or drag and drop it here",
                           file_types=["audio"], type="filepath")
            a_btn = gr.Button("Check Audio", elem_classes="scan-btn")
            a_out = gr.Textbox(label="Result", interactive=False, lines=2)

    members = "".join(f'<span class="member">{m}</span>' for m in TEAM_MEMBERS)
    gr.HTML(f"""<div class="footer">
      <div class="footer-title">Team</div>
      <div class="members">{members}</div>
      <a class="gh" href="{GITHUB_URL}" target="_blank">GitHub &#8599;</a>
      <div class="disclaimer">
        <b>Disclaimer</b>
        <p>This website relies on an AI model, so results may be inaccurate or incorrect.
        Results are approximate and should not be taken as definitive proof; always verify independently.</p>
      </div>
    </div>""")

    i_btn.click(predict_image, i_in, i_out)
    v_btn.click(predict_video, v_in, v_out)
    a_btn.click(predict_audio, a_in, a_out)

if __name__ == "__main__":
    demo.launch()
