# -*- coding: utf-8 -*-
"""Theme, animation, and dashboard content for the Deepfake Detector app."""

from __future__ import annotations

import html as _html
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_NAME = "Deepfake Detector"
GITHUB_URL = "https://github.com/Farahat911/AI-Deepfake-detector"

MODALITY_AR = {"image": "الصور", "audio": "الصوت", "video": "الفيديو"}

TEAM_MEMBERS = [
    {"name": "Amir Elsaeed Eltoni", "github": "https://github.com/amir-eltoni"},
    {"name": "Mohammed Metewlly Farahat", "github": "https://github.com/Farahat911"},
    {"name": "Ahmed Hossam Awad", "github": "https://github.com/AhmedHossam-27"},
    {"name": "Hassan Ahmed elhersh", "github": "https://github.com/hassanahmedelhersh007"},
    {"name": "Aya Ahmed Adel", "github": "https://github.com/ayaahmedadel3040-droid"},
    {"name": "Ganna Mohamed Ragab", "github": "https://github.com/gannaragab9-bot"},
]

METRICS = [
    {
        "key": "video",
        "icon": "🎬",
        "modality": "فيديو",
        "model": "Multi-Frame CNN",
        "architecture": "EfficientNet-B0 + تجميع 20 إطارًا",
        "samples": 981,
        "accuracy": 99.39,
        "balanced": 98.39,
        "precision": 99.53,
        "recall": 99.76,
        "f1": 99.65,
        "fpr": 2.99,
        "threshold": "0.85",
        "color": "#a78bfa",
        "best": True,
    },
    {
        "key": "image",
        "icon": "🖼️",
        "modality": "صور",
        "model": "ResNet-50",
        "architecture": "ResNet-50 مُعاد تدريبه",
        "samples": 9967,
        "accuracy": 95.58,
        "balanced": 95.56,
        "precision": 92.77,
        "recall": 98.88,
        "f1": 95.73,
        "fpr": 7.75,
        "threshold": "0.50",
        "color": "#22d3ee",
        "best": False,
    },
    {
        "key": "audio_hgb",
        "icon": "🔊",
        "modality": "صوت",
        "model": "HistGradientBoosting",
        "architecture": "ميزات صوتية + HistGradientBoosting",
        "samples": 890,
        "accuracy": 95.06,
        "balanced": 95.00,
        "precision": 97.34,
        "recall": 92.41,
        "f1": 94.81,
        "fpr": 2.42,
        "threshold": "—",
        "color": "#34d399",
        "best": True,
    },
    {
        "key": "audio_rf",
        "icon": "🌲",
        "modality": "صوت",
        "model": "Random Forest",
        "architecture": "ميزات صوتية + Random Forest",
        "samples": 890,
        "accuracy": 92.13,
        "balanced": 92.04,
        "precision": 95.74,
        "recall": 87.82,
        "f1": 91.61,
        "fpr": 3.74,
        "threshold": "—",
        "color": "#fbbf24",
        "best": False,
    },
]

DATASETS = [
    {
        "icon": "🖼️",
        "name": "DeepDetect-2025",
        "type": "صور",
        "desc": "مجموعة صور واقعية ومُولّدة استُخدمت لتدريب وتقييم ResNet-50.",
        "url": "https://www.kaggle.com/datasets/ayushmandatta1/deepdetect-2025",
    },
    {
        "icon": "🔊",
        "name": "Audio Deepfake Detection",
        "type": "صوت",
        "desc": "عينات صوتية حقيقية ومزيفة لاستخراج ميزات MFCC والطيف والطاقة.",
        "url": "https://www.kaggle.com/datasets/adarshsingh0903/audio-deepfake-detection-dataset",
    },
    {
        "icon": "🎬",
        "name": "Celeb-DF v2",
        "type": "فيديو",
        "desc": "مقابلات واقعية وفيديوهات تزييف عميق عالية الجودة لاختبار النموذج.",
        "url": "https://www.kaggle.com/datasets/reubensuju/celeb-df-v2",
    },
    {
        "icon": "🎥",
        "name": "Deepfake Detection Challenge",
        "type": "فيديو",
        "desc": "DFDC من Meta لتنويع سيناريوهات الفيديو وظروف الإضاءة والضغط.",
        "url": "https://www.kaggle.com/competitions/deepfake-detection-challenge/overview",
    },
]

PIPELINES = [
    {
        "icon": "🖼️",
        "title": "نموذج الصور",
        "badge": "Image",
        "architecture": "ResNet-50",
        "checkpoint": "best_resnet50_dd_only.pt",
        "dataset": "DeepDetect-2025 + بيانات مخصصة",
        "threshold": "عتبة 0.50",
        "color": "#22d3ee",
        "steps": [
            "01_prepare_data.py",
            "02_train.py",
            "03_evaluate.py",
            "04_error_analysis.py",
            "05_predict_folder.py",
            "06_confusion_matrix.py",
        ],
    },
    {
        "icon": "🔊",
        "title": "نموذج الصوت",
        "badge": "Audio",
        "architecture": "HistGradientBoosting + Random Forest",
        "checkpoint": "final_audio_deepfake_model.joblib",
        "dataset": "Audio Deepfake Detection + بيانات مخصصة",
        "threshold": "HGB هو النموذج النهائي",
        "color": "#34d399",
        "steps": [
            "prepare_data.py",
            "train.py",
            "evaluate.py",
            "predict.py",
        ],
    },
    {
        "icon": "🎬",
        "title": "نموذج الفيديو",
        "badge": "Video",
        "architecture": "Multi-Frame CNN · EfficientNet-B0",
        "checkpoint": "model.pt",
        "dataset": "Celeb-DF v2 + DFDC + بيانات مخصصة",
        "threshold": "عتبة 0.85",
        "color": "#a78bfa",
        "steps": [
            "clean_data.py",
            "train.py",
            "evaluate.py",
        ],
    },
]

TECH_STACK = [
    ("Python", "🐍"),
    ("PyTorch", "🔥"),
    ("Torchvision", "🧠"),
    ("scikit-learn", "📊"),
    ("Librosa", "🎵"),
    ("OpenCV", "👁️"),
    ("Gradio", "💻"),
    ("NumPy", "🔢"),
    ("Pandas", "🐼"),
    ("Matplotlib", "📈"),
    ("kagglehub", "☁️"),
    ("Git LFS", "📦"),
]

PROJECT_TREE = """AI-Deepfake-detector/
├── app.py                      # واجهة Gradio + منطق التنبؤ
├── ui.py                       # التصميم، الأنيميشن، ومحتوى اللوحة
├── requirements.txt
├── README.md
├── Comparison Charts/
│   ├── chart1_modality_comparison.png
│   ├── chart2_audio_ablation.png
│   └── chart3_error_rates.png
└── models/
    ├── model_1/                # الصور
    │   ├── 01_prepare_data.py ... 06_confusion_matrix.py
    │   ├── best_resnet50_dd_only.pt
    │   └── confusion_matrix.png
    ├── model_2/                # الصوت
    │   ├── features.py, prepare_data.py, train.py
    │   ├── evaluate.py, predict.py
    │   └── assets/final_audio_deepfake_model.joblib
    └── model_3/                # الفيديو
        ├── clean_data.py, train.py, evaluate.py
        ├── model.pt
        └── report.txt"""


# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------

CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700;800;900&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
  --bg: #040713;
  --bg-soft: #070d1f;
  --panel: rgba(13, 21, 43, .72);
  --panel-2: rgba(17, 29, 58, .55);
  --border: rgba(126, 169, 255, .16);
  --border-strong: rgba(126, 169, 255, .32);
  --text: #eef3ff;
  --muted: #98a8ca;
  --muted-2: #7788ab;
  --cyan: #22d3ee;
  --blue: #3b82f6;
  --violet: #a78bfa;
  --pink: #f472b6;
  --emerald: #34d399;
  --amber: #fbbf24;
  --red: #fb7185;
  --radius: 22px;
  --shadow: 0 24px 60px -34px rgba(0, 0, 0, .95);
  --font-ar: 'Cairo', 'Segoe UI', Tahoma, sans-serif;
  --font-en: 'Space Grotesk', 'Segoe UI', sans-serif;
}

html { background: var(--bg); scroll-behavior: smooth; }

body {
  background: var(--bg) !important;
  color: var(--text);
  font-family: var(--font-ar);
}

gradio-app {
  background-color: #040713 !important;
  color: var(--text) !important;
  background-image:
    radial-gradient(1100px 620px at 92% -8%, rgba(124, 58, 237, .14), transparent 62%),
    radial-gradient(1000px 650px at 0% 0%, rgba(6, 182, 212, .10), transparent 58%) !important;
  min-height: 100vh;
}

.gradio-container {
  max-width: 1440px !important;
  margin: 0 auto !important;
  padding: 20px clamp(14px, 3vw, 34px) 56px !important;
  min-height: 100vh;
  direction: rtl;
  color: var(--text) !important;
  font-family: var(--font-ar) !important;
  background-color: #040713 !important;
  background-image:
    radial-gradient(1000px 560px at 90% -10%, rgba(124, 58, 237, .16), transparent 62%),
    radial-gradient(950px 600px at 0% 0%, rgba(6, 182, 212, .12), transparent 58%),
    radial-gradient(900px 900px at 50% 110%, rgba(59, 130, 246, .08), transparent 65%) !important;
  position: relative;
}

.gradio-container::before {
  content: "";
  position: fixed;
  inset: 0;
  pointer-events: none;
  background-image:
    linear-gradient(rgba(148, 163, 184, .035) 1px, transparent 1px),
    linear-gradient(90deg, rgba(148, 163, 184, .035) 1px, transparent 1px);
  background-size: 54px 54px;
  -webkit-mask-image: radial-gradient(ellipse at 50% 18%, #000 25%, transparent 78%);
  mask-image: radial-gradient(ellipse at 50% 18%, #000 25%, transparent 78%);
  z-index: 0;
}

.gradio-container > * { position: relative; z-index: 1; }

.gradio-container,
.gradio-container button,
.gradio-container input,
.gradio-container textarea,
.gradio-container select {
  font-family: var(--font-ar) !important;
}

.gradio-container .prose { direction: rtl; text-align: right; }
.gradio-container .prose p, .gradio-container .prose h1,
.gradio-container .prose h2, .gradio-container .prose h3,
.gradio-container .prose h4 { margin: 0; }
.gradio-container .prose ul, .gradio-container .prose ol { margin: 0; padding-inline-start: 1.1em; }

bdi, .ltr, code, pre { direction: ltr; unicode-bidi: isolate; }
code, pre { font-family: Consolas, 'SFMono-Regular', monospace !important; }

footer { display: none !important; }

::selection { background: rgba(34, 211, 238, .32); color: #fff; }

::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-track { background: #060b18; }
::-webkit-scrollbar-thumb {
  background: linear-gradient(180deg, #1e3a6e, #26356b);
  border-radius: 99px;
  border: 2px solid #060b18;
}
::-webkit-scrollbar-thumb:hover { background: #31549a; }

/* ------------------------------------------------------------------ */
/* Hero                                                               */
/* ------------------------------------------------------------------ */
.hero {
  position: relative;
  overflow: hidden;
  border-radius: 32px;
  border: 1px solid rgba(126, 169, 255, .20);
  padding: clamp(34px, 5vw, 58px) clamp(18px, 4vw, 46px) clamp(30px, 4vw, 44px);
  text-align: center;
  background:
    linear-gradient(150deg, rgba(17, 29, 60, .93), rgba(7, 12, 28, .90)),
    radial-gradient(700px 280px at 50% -12%, rgba(96, 165, 250, .28), transparent 65%);
  box-shadow: 0 34px 90px -42px rgba(0, 0, 0, .95), inset 0 1px 0 rgba(255, 255, 255, .055);
  isolation: isolate;
}

.hero::before {
  content: "";
  position: absolute;
  inset: 0;
  background: radial-gradient(760px 300px at 50% -16%, rgba(96, 165, 250, .28), transparent 66%);
  pointer-events: none;
  z-index: 0;
}

.hero::after {
  content: "";
  position: absolute;
  width: 520px;
  height: 520px;
  border-radius: 50%;
  border: 1px solid rgba(34, 211, 238, .12);
  top: -310px;
  left: -150px;
  animation: spinSlow 34s linear infinite;
  pointer-events: none;
  z-index: 0;
}

.hero-grid {
  position: absolute;
  inset: 0;
  background-image:
    linear-gradient(rgba(148, 184, 255, .045) 1px, transparent 1px),
    linear-gradient(90deg, rgba(148, 184, 255, .045) 1px, transparent 1px);
  background-size: 46px 46px;
  -webkit-mask-image: radial-gradient(ellipse at 50% 10%, #000 15%, transparent 72%);
  mask-image: radial-gradient(ellipse at 50% 10%, #000 15%, transparent 72%);
  pointer-events: none;
  z-index: 0;
}

.hero-spotlight {
  position: absolute;
  inset: 0;
  background: radial-gradient(560px circle at var(--mx, 50%) var(--my, 30%), rgba(96, 165, 250, .13), transparent 65%);
  pointer-events: none;
  z-index: 0;
  transition: background .2s ease;
}

.hero-orb {
  position: absolute;
  border-radius: 50%;
  filter: blur(70px);
  opacity: .42;
  pointer-events: none;
  z-index: 0;
}

.orb-1 { width: 280px; height: 280px; background: #0ea5e9; right: -80px; top: -110px; animation: floatY 9s ease-in-out infinite; }
.orb-2 { width: 240px; height: 240px; background: #7c3aed; left: -70px; bottom: -120px; animation: floatY 12s ease-in-out infinite reverse; }

.hero-content { position: relative; z-index: 2; }

.hero-eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  padding: 8px 16px;
  border-radius: 999px;
  background: rgba(34, 211, 238, .07);
  border: 1px solid rgba(34, 211, 238, .24);
  color: #a5f3fc;
  font-size: 12px;
  font-weight: 700;
  letter-spacing: .2px;
  box-shadow: 0 0 30px -12px rgba(34, 211, 238, .55);
  animation: fadeUp .7s both;
}

.hero-eyebrow .version {
  color: #dbeafe;
  background: rgba(255, 255, 255, .08);
  border-radius: 999px;
  padding: 2px 8px;
  font-size: 10px;
  direction: ltr;
}

.live-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--emerald);
  box-shadow: 0 0 0 0 rgba(52, 211, 153, .75);
  animation: livePulse 2.1s infinite;
}

.hero h1 {
  margin: 18px 0 6px;
  font-family: var(--font-ar);
  font-size: clamp(42px, 6.4vw, 82px);
  line-height: 1.06;
  font-weight: 900;
  letter-spacing: -1.5px;
  color: #fff;
  animation: fadeUp .8s .06s both;
}

.gradient-text {
  background: linear-gradient(100deg, #22d3ee 0%, #60a5fa 24%, #a78bfa 52%, #f472b6 74%, #22d3ee 100%);
  background-size: 300% 100%;
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
  animation: gradientShift 7s linear infinite;
}

.hero-en {
  font-family: var(--font-en);
  direction: ltr;
  font-size: clamp(10px, 1.2vw, 13px);
  letter-spacing: clamp(2px, .8vw, 7px);
  color: #7f93b9;
  font-weight: 600;
  margin-bottom: 16px;
  animation: fadeUp .8s .1s both;
}

.hero-desc {
  max-width: 720px;
  margin: 0 auto;
  color: #b7c5e4;
  font-size: clamp(14px, 1.6vw, 17px);
  line-height: 1.9;
  animation: fadeUp .8s .14s both;
}

.hero-actions {
  display: flex;
  align-items: center;
  justify-content: center;
  flex-wrap: wrap;
  gap: 12px;
  margin: 26px 0 8px;
  animation: fadeUp .8s .18s both;
}

.cta-primary,
.cta-secondary {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 9px;
  padding: 13px 24px;
  border-radius: 14px;
  font-size: 15px;
  font-weight: 800;
  text-decoration: none !important;
  transition: transform .25s ease, box-shadow .25s ease, border-color .25s ease, background .25s ease;
  position: relative;
  overflow: hidden;
}

.cta-primary {
  background: linear-gradient(110deg, #06b6d4, #3b82f6 55%, #8b5cf6);
  color: #fff !important;
  box-shadow: 0 16px 40px -14px rgba(59, 130, 246, .7);
}

.cta-primary::after {
  content: "";
  position: absolute;
  top: 0;
  bottom: 0;
  width: 44%;
  left: -70%;
  background: linear-gradient(90deg, transparent, rgba(255, 255, 255, .28), transparent);
  transform: skewX(-18deg);
  transition: left .65s ease;
}

.cta-primary:hover::after { left: 130%; }
.cta-primary:hover { transform: translateY(-3px); box-shadow: 0 22px 50px -16px rgba(59, 130, 246, .85); }

.cta-secondary {
  background: rgba(255, 255, 255, .035);
  border: 1px solid rgba(148, 184, 255, .24);
  color: #dbe8ff !important;
  backdrop-filter: blur(10px);
}

.cta-secondary:hover {
  transform: translateY(-3px);
  border-color: rgba(148, 184, 255, .5);
  background: rgba(255, 255, 255, .07);
}

.hero-chips {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 8px;
  margin-top: 22px;
  animation: fadeUp .8s .22s both;
}

.chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 7px 13px;
  border-radius: 999px;
  border: 1px solid rgba(148, 184, 255, .14);
  background: rgba(255, 255, 255, .03);
  color: #c6d5f2;
  font-size: 12px;
  font-weight: 600;
  transition: transform .2s ease, border-color .2s ease, background .2s ease;
}

.chip:hover { transform: translateY(-2px); border-color: rgba(34, 211, 238, .35); background: rgba(34, 211, 238, .06); }

.hero-mini-stats {
  display: flex;
  justify-content: center;
  flex-wrap: wrap;
  gap: 0;
  margin-top: 26px;
  animation: fadeUp .8s .26s both;
}

.hero-mini-stats > div {
  padding: 4px 26px;
  border-inline-end: 1px solid rgba(148, 184, 255, .14);
  text-align: center;
}

.hero-mini-stats > div:last-child { border-inline-end: 0; }
.hero-mini-stats b { display: block; font-family: var(--font-en); direction: ltr; font-size: 22px; color: #fff; }
.hero-mini-stats span { font-size: 11px; color: var(--muted-2); }

/* ------------------------------------------------------------------ */
/* Tabs                                                               */
/* ------------------------------------------------------------------ */
#main-tabs { margin-top: 26px; }

#main-tabs .tab-container[role="tablist"] {
  display: flex;
  gap: 6px;
  width: max-content;
  max-width: 100%;
  margin: 0 auto 20px;
  padding: 6px;
  border-radius: 16px;
  border: 1px solid var(--border);
  background: rgba(9, 16, 34, .78);
  box-shadow: 0 20px 50px -34px #000;
  backdrop-filter: blur(20px);
}

#main-tabs button[role="tab"] {
  border: 0 !important;
  background: transparent !important;
  color: var(--muted) !important;
  padding: 10px 22px !important;
  border-radius: 11px !important;
  font-family: var(--font-ar) !important;
  font-size: 14px !important;
  font-weight: 800 !important;
  line-height: 1.4 !important;
  transition: background .25s ease, color .25s ease, box-shadow .25s ease, transform .2s ease;
}

#main-tabs button[role="tab"]:hover { color: #fff !important; background: rgba(255, 255, 255, .04) !important; }

#main-tabs button[role="tab"].selected,
#main-tabs button[role="tab"][aria-selected="true"] {
  color: #fff !important;
  background: linear-gradient(110deg, rgba(34, 211, 238, .17), rgba(139, 92, 246, .24)) !important;
  box-shadow: inset 0 0 0 1px rgba(103, 232, 249, .26), 0 6px 20px -10px rgba(34, 211, 238, .45);
}

#main-tabs .overflow-menu > button,
#dashboard-tabs .overflow-menu > button {
  width: 34px !important;
  height: 34px !important;
  border-radius: 10px !important;
  background: rgba(9, 16, 34, .9) !important;
  border: 1px solid var(--border) !important;
  color: #c5d7f6 !important;
  transition: border-color .2s ease, background .2s ease;
}

#main-tabs .overflow-menu > button:hover,
#dashboard-tabs .overflow-menu > button:hover {
  border-color: var(--border-strong) !important;
  background: rgba(18, 31, 62, .95) !important;
}

#main-tabs .overflow-dropdown,
#dashboard-tabs .overflow-dropdown {
  background: rgba(8, 14, 30, .98) !important;
  border: 1px solid var(--border-strong) !important;
  border-radius: 12px !important;
  box-shadow: 0 18px 40px -18px #000 !important;
  padding: 6px !important;
  backdrop-filter: blur(18px);
  z-index: 60;
}

#main-tabs .overflow-dropdown button,
#dashboard-tabs .overflow-dropdown button {
  width: 100%;
  padding: 8px 12px !important;
  border: 0 !important;
  border-radius: 8px !important;
  background: transparent !important;
  color: #cfe1ff !important;
  font-family: var(--font-ar) !important;
  font-size: 12px !important;
  font-weight: 700 !important;
  text-align: right !important;
}

#main-tabs .overflow-dropdown button:hover,
#dashboard-tabs .overflow-dropdown button:hover {
  background: rgba(96, 165, 250, .13) !important;
}

#dashboard-tabs { margin-top: 6px; }

#dashboard-tabs .tab-container[role="tablist"] {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  width: max-content;
  max-width: 100%;
  margin: 0 0 16px;
  padding: 5px;
  border-radius: 14px;
  border: 1px solid var(--border);
  background: rgba(8, 14, 30, .62);
}

#dashboard-tabs button[role="tab"] {
  border: 0 !important;
  background: transparent !important;
  color: var(--muted) !important;
  padding: 8px 15px !important;
  border-radius: 9px !important;
  font-family: var(--font-ar) !important;
  font-size: 12.5px !important;
  font-weight: 700 !important;
  transition: background .2s ease, color .2s ease;
}

#dashboard-tabs button[role="tab"].selected,
#dashboard-tabs button[role="tab"][aria-selected="true"] {
  color: #eaf2ff !important;
  background: rgba(59, 130, 246, .18) !important;
  box-shadow: inset 0 0 0 1px rgba(96, 165, 250, .25);
}

/* ------------------------------------------------------------------ */
/* Shared headings and cards                                          */
/* ------------------------------------------------------------------ */
.section-head {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 18px;
  flex-wrap: wrap;
  margin: 30px 4px 16px;
}

.section-head .kicker {
  color: var(--cyan);
  font-family: var(--font-en);
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 3.2px;
  direction: ltr;
  display: inline-block;
}

.section-head h2 {
  margin: 5px 0 0;
  font-size: clamp(24px, 3vw, 34px);
  line-height: 1.24;
  font-weight: 900;
  color: #fff;
}

.section-head p {
  margin: 7px 0 0;
  color: var(--muted);
  max-width: 700px;
  line-height: 1.85;
  font-size: 13.5px;
}

.section-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 8px 13px;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: rgba(255, 255, 255, .03);
  color: #b8c8e9;
  font-size: 11.5px;
  font-weight: 700;
  white-space: nowrap;
}

.glass-card {
  position: relative;
  overflow: hidden;
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 22px;
  background: linear-gradient(160deg, rgba(17, 29, 58, .76), rgba(8, 13, 29, .91));
  box-shadow: var(--shadow);
}

.glass-card::before {
  content: "";
  position: absolute;
  inset: 0 0 auto;
  height: 2px;
  background: linear-gradient(90deg, transparent, rgba(96, 165, 250, .45), transparent);
  opacity: .75;
}

.card-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 14px;
  margin-bottom: 16px;
}

.card-head .kicker {
  color: var(--muted-2);
  font-family: var(--font-en);
  font-size: 9.5px;
  letter-spacing: 2.6px;
  font-weight: 700;
  direction: ltr;
  display: block;
}

.card-head h3 { margin: 5px 0 0; font-size: 19px; font-weight: 900; color: #fff; }
.card-head p { margin: 5px 0 0; font-size: 12px; color: var(--muted); line-height: 1.7; }

.pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 5px 10px;
  border-radius: 999px;
  border: 1px solid rgba(148, 184, 255, .18);
  background: rgba(255, 255, 255, .04);
  color: #c7d6f4;
  font-size: 10.5px;
  font-weight: 700;
  white-space: nowrap;
}

.pill.gold {
  color: #fde68a;
  border-color: rgba(251, 191, 36, .28);
  background: rgba(251, 191, 36, .08);
}

/* ------------------------------------------------------------------ */
/* Detector cards                                                     */
/* ------------------------------------------------------------------ */
.scan-grid { gap: 16px !important; align-items: stretch; }
.scan-grid > .column { padding: 0 !important; }

.scan-card {
  position: relative;
  overflow: hidden;
  direction: rtl;
  color: var(--text) !important;
  padding: 20px !important;
  border: 1px solid var(--border) !important;
  border-radius: 24px !important;
  background: linear-gradient(165deg, rgba(18, 30, 60, .87), rgba(8, 13, 29, .94)) !important;
  box-shadow: 0 24px 60px -42px rgba(0, 0, 0, .95);
  transition: transform .35s cubic-bezier(.22, 1, .36, 1), border-color .35s ease, box-shadow .35s ease;
  animation: fadeUp .7s both;
}

.scan-card:nth-child(2) { animation-delay: .08s; }
.scan-card:nth-child(3) { animation-delay: .16s; }

.scan-card::before {
  content: "";
  position: absolute;
  inset: 0 0 auto;
  height: 2px;
  background: linear-gradient(90deg, transparent, var(--accent), transparent);
}

.scan-card::after {
  content: "";
  position: absolute;
  width: 260px;
  height: 260px;
  border-radius: 50%;
  background: var(--accent);
  opacity: .065;
  filter: blur(55px);
  top: -140px;
  left: -90px;
  pointer-events: none;
}

.scan-card:hover {
  transform: translateY(-6px);
  border-color: var(--accent-border) !important;
  box-shadow: 0 34px 70px -38px rgba(0, 0, 0, .98), 0 0 0 1px var(--accent-border);
}

.image-card { --accent: #22d3ee; --accent-2: #3b82f6; --accent-soft: rgba(34, 211, 238, .12); --accent-border: rgba(34, 211, 238, .36); }
.video-card { --accent: #a78bfa; --accent-2: #8b5cf6; --accent-soft: rgba(167, 139, 250, .12); --accent-border: rgba(167, 139, 250, .36); }
.audio-card { --accent: #34d399; --accent-2: #10b981; --accent-soft: rgba(52, 211, 153, .12); --accent-border: rgba(52, 211, 153, .36); }

.scan-line {
  position: absolute;
  left: 0;
  right: 0;
  top: 0;
  height: 90px;
  background: linear-gradient(to bottom, transparent, var(--accent-soft), transparent);
  opacity: 0;
  pointer-events: none;
  transition: opacity .3s ease;
}

.scan-card:hover .scan-line { opacity: .8; animation: scanSweep 3.6s linear infinite; }

.scan-head {
  display: flex;
  align-items: center;
  gap: 12px;
  position: relative;
  z-index: 1;
  margin-bottom: 14px;
}

.scan-icon {
  width: 50px;
  height: 50px;
  flex: 0 0 50px;
  display: grid;
  place-items: center;
  border-radius: 15px;
  font-size: 23px;
  background: linear-gradient(145deg, var(--accent-soft), rgba(255, 255, 255, .025));
  border: 1px solid var(--accent-border);
  box-shadow: 0 10px 24px -16px var(--accent);
}

.scan-title h3 { margin: 0; font-size: 20px; font-weight: 900; color: #fff; line-height: 1.3; }
.scan-title p { margin: 2px 0 0; font-size: 11.5px; color: var(--muted); line-height: 1.5; }
.scan-tag {
  margin-inline-start: auto;
  padding: 4px 9px;
  border-radius: 999px;
  border: 1px solid var(--accent-border);
  background: var(--accent-soft);
  color: var(--accent);
  font-family: var(--font-en);
  font-size: 9px;
  font-weight: 700;
  letter-spacing: 1.2px;
  direction: ltr;
}

.scan-card .block { direction: rtl !important; background: transparent !important; }
.scan-card .block.auto-margin { border-color: rgba(148, 184, 255, .15) !important; }
.scan-card [data-testid="upload-text"] { font-size: 0 !important; color: var(--muted) !important; line-height: 1.6; }
.scan-card [data-testid="upload-text"] .or { display: none !important; }
.scan-card [data-testid="upload-text"]::after {
  content: "اسحب الملف إلى هنا أو اضغط للرفع";
  display: block;
  font-family: var(--font-ar);
  font-size: 12px;
  line-height: 1.8;
  font-weight: 600;
  color: var(--muted);
}
.scan-card .image-container,
.scan-card .video-container,
.scan-card .audio-container {
  border-radius: 16px !important;
  overflow: hidden !important;
  border: 1px solid rgba(148, 184, 255, .13) !important;
  background: rgba(4, 8, 18, .55) !important;
}
.scan-card [data-testid="upload-icon"] { color: var(--accent) !important; opacity: .8; }
.scan-card .upload-container { background: rgba(7, 13, 28, .38) !important; }

.scan-card .icon-button-wrapper {
  top: 10px !important;
  inset-inline: auto 10px !important;
  gap: 5px !important;
  padding: 0 !important;
  border: 0 !important;
  background: transparent !important;
  box-shadow: none !important;
}
.scan-card .icon-button {
  width: 28px !important;
  height: 28px !important;
  padding: 5px !important;
  border-radius: 9px !important;
  background: rgba(5, 10, 22, .78) !important;
  border: 1px solid rgba(148, 184, 255, .2) !important;
  color: #cfe1ff !important;
  backdrop-filter: blur(10px);
  box-shadow: 0 6px 16px -10px #000;
  transition: background .2s ease, border-color .2s ease, transform .2s ease;
}
.scan-card .icon-button:hover {
  background: rgba(15, 27, 54, .92) !important;
  border-color: rgba(148, 184, 255, .42) !important;
  transform: translateY(-1px);
}

.scan-actions { gap: 8px !important; margin-top: 2px; }

.scan-btn {
  position: relative;
  overflow: hidden;
  border: 0 !important;
  border-radius: 13px !important;
  padding: 11px 16px !important;
  background: linear-gradient(110deg, var(--accent), var(--accent-2)) !important;
  color: #fff !important;
  font-family: var(--font-ar) !important;
  font-size: 14px !important;
  font-weight: 800 !important;
  box-shadow: 0 12px 28px -14px var(--accent);
  transition: transform .22s ease, box-shadow .22s ease, filter .22s ease;
}

.scan-btn::after {
  content: "";
  position: absolute;
  top: 0;
  bottom: 0;
  width: 40%;
  left: -70%;
  background: linear-gradient(90deg, transparent, rgba(255, 255, 255, .32), transparent);
  transform: skewX(-18deg);
  transition: left .6s ease;
}

.scan-btn:hover { transform: translateY(-2px); filter: brightness(1.08); box-shadow: 0 18px 34px -14px var(--accent); }
.scan-btn:hover::after { left: 130%; }

.ghost-btn {
  flex: 0 0 auto;
  border: 1px solid rgba(148, 184, 255, .18) !important;
  border-radius: 13px !important;
  padding: 11px 14px !important;
  background: rgba(255, 255, 255, .03) !important;
  color: var(--muted) !important;
  font-family: var(--font-ar) !important;
  font-size: 12px !important;
  font-weight: 700 !important;
  box-shadow: none !important;
  transition: background .2s ease, color .2s ease, border-color .2s ease;
}

.ghost-btn:hover { background: rgba(255, 255, 255, .07) !important; color: #fff !important; border-color: rgba(148, 184, 255, .34) !important; }

/* ------------------------------------------------------------------ */
/* Result cards                                                       */
/* ------------------------------------------------------------------ */
.result-slot { margin-top: 4px; }
.result-slot .html-container { padding: 0 !important; }
.result-slot .prose { direction: rtl; text-align: right; }

.result-empty {
  min-height: 112px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 7px;
  padding: 16px;
  border-radius: 16px;
  border: 1px dashed rgba(148, 184, 255, .18);
  background: rgba(255, 255, 255, .015);
  color: var(--muted);
  text-align: center;
}

.result-empty .empty-icon {
  width: 38px;
  height: 38px;
  display: grid;
  place-items: center;
  border-radius: 50%;
  border: 1px solid rgba(148, 184, 255, .18);
  color: #8fa6d3;
  font-size: 16px;
  animation: softPulse 2.8s ease-in-out infinite;
}

.result-empty b { color: #c4d4f1; font-size: 12.5px; font-weight: 700; }
.result-empty small { color: var(--muted-2); font-size: 11px; }

.result-card {
  position: relative;
  overflow: hidden;
  padding: 16px;
  border-radius: 16px;
  border: 1px solid var(--border);
  animation: resultIn .55s cubic-bezier(.22, 1, .36, 1) both;
}

.result-card::after {
  content: "";
  position: absolute;
  inset: 0;
  background: linear-gradient(120deg, transparent 20%, rgba(255, 255, 255, .055) 50%, transparent 80%);
  transform: translateX(-100%);
  animation: sheen 1.6s .25s ease;
  pointer-events: none;
}

.result-card.real { background: linear-gradient(140deg, rgba(16, 185, 129, .14), rgba(16, 185, 129, .035)); border-color: rgba(52, 211, 153, .36); }
.result-card.fake { background: linear-gradient(140deg, rgba(244, 114, 182, .14), rgba(244, 114, 182, .035)); border-color: rgba(244, 114, 182, .38); }
.result-card.error { background: linear-gradient(140deg, rgba(251, 113, 133, .13), rgba(251, 113, 133, .03)); border-color: rgba(251, 113, 133, .34); }

.result-top { display: flex; align-items: center; gap: 12px; position: relative; z-index: 1; }

.result-icon {
  width: 50px;
  height: 50px;
  flex: 0 0 50px;
  display: grid;
  place-items: center;
  border-radius: 50%;
  font-size: 22px;
  border: 1px solid var(--border);
  background: rgba(255, 255, 255, .04);
}

.result-card.real .result-icon { color: var(--emerald); border-color: rgba(52, 211, 153, .38); box-shadow: 0 0 26px -10px rgba(52, 211, 153, .65); }
.result-card.fake .result-icon { color: var(--pink); border-color: rgba(244, 114, 182, .4); box-shadow: 0 0 26px -10px rgba(244, 114, 182, .65); }
.result-card.error .result-icon { color: var(--red); border-color: rgba(251, 113, 133, .38); }

.result-label { font-size: 10.5px; color: var(--muted); font-weight: 700; letter-spacing: .2px; }
.result-verdict { margin: 1px 0 2px; font-size: 23px; font-weight: 900; line-height: 1.25; }
.result-card.real .result-verdict { color: #4ade80; }
.result-card.fake .result-verdict { color: #f472b6; }
.result-card.error .result-verdict { color: #fb7185; font-size: 18px; }
.result-desc { margin: 0; color: var(--muted); font-size: 11px; line-height: 1.65; }

.result-meta {
  position: relative;
  z-index: 1;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
  margin-top: 11px;
  padding-top: 9px;
  border-top: 1px solid rgba(148, 184, 255, .1);
  color: var(--muted-2);
  font-size: 10px;
}

.result-meta .ltr { font-family: var(--font-en); }

.trust-note {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 9px;
  flex-wrap: wrap;
  margin-top: 16px;
  padding: 11px 16px;
  border-radius: 14px;
  border: 1px solid rgba(148, 184, 255, .12);
  background: rgba(255, 255, 255, .018);
  color: var(--muted-2);
  font-size: 11.5px;
  text-align: center;
}

.trust-note b { color: #c3d2ef; }

/* ------------------------------------------------------------------ */
/* Dashboard                                                          */
/* ------------------------------------------------------------------ */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 14px;
  margin-top: 4px;
}

.kpi-card {
  position: relative;
  overflow: hidden;
  padding: 19px 20px;
  border-radius: 20px;
  border: 1px solid var(--border);
  background: linear-gradient(160deg, rgba(17, 29, 58, .78), rgba(8, 13, 29, .92));
  box-shadow: var(--shadow);
  transition: transform .3s cubic-bezier(.22, 1, .36, 1), border-color .3s ease, box-shadow .3s ease;
  animation: fadeUp .65s both;
}

.kpi-card:nth-child(2) { animation-delay: .06s; }
.kpi-card:nth-child(3) { animation-delay: .12s; }
.kpi-card:nth-child(4) { animation-delay: .18s; }

.kpi-card::before {
  content: "";
  position: absolute;
  width: 160px;
  height: 160px;
  border-radius: 50%;
  background: var(--kpi);
  opacity: .07;
  filter: blur(38px);
  top: -70px;
  left: -40px;
}

.kpi-card:hover {
  transform: translateY(-5px);
  border-color: var(--kpi-border);
  box-shadow: 0 30px 60px -34px rgba(0, 0, 0, .95), 0 0 0 1px var(--kpi-border);
}

.kpi-icon {
  width: 38px;
  height: 38px;
  display: grid;
  place-items: center;
  border-radius: 11px;
  font-size: 17px;
  background: var(--kpi-soft);
  border: 1px solid var(--kpi-border);
  margin-bottom: 12px;
}

.kpi-value {
  font-family: var(--font-en);
  direction: ltr;
  font-size: clamp(30px, 3.3vw, 42px);
  line-height: 1.05;
  font-weight: 700;
  letter-spacing: -1.5px;
  color: #fff !important;
  -webkit-text-fill-color: #fff;
  text-shadow: 0 0 34px rgba(96, 165, 250, .22);
}

.kpi-title { margin-top: 5px; color: #d7e3fb; font-size: 13px; font-weight: 800; }
.kpi-sub { margin-top: 2px; color: var(--muted-2); font-size: 10.5px; line-height: 1.6; }

.split-grid {
  display: grid;
  grid-template-columns: 1.08fr .92fr;
  gap: 15px;
  margin-top: 15px;
}

.bench-list { display: flex; flex-direction: column; gap: 14px; margin-top: 4px; }

.bench-row {
  display: grid;
  grid-template-columns: minmax(130px, 168px) minmax(90px, 1fr) 62px;
  align-items: center;
  gap: 12px;
}

.bench-name { display: flex; align-items: center; gap: 8px; min-width: 0; }
.bench-name b { display: block; color: #e9f0ff; font-size: 12px; font-weight: 800; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.bench-name small { display: block; color: var(--muted-2); font-size: 9.5px; }
.bench-name .dot { flex: 0 0 8px; }

.dot { width: 8px; height: 8px; border-radius: 50%; background: var(--c); box-shadow: 0 0 12px -2px var(--c); }

.bench-track { height: 11px; border-radius: 999px; background: rgba(255, 255, 255, .055); overflow: hidden; direction: ltr; }
.bench-fill {
  display: block;
  height: 100%;
  width: var(--w);
  border-radius: 999px;
  background: linear-gradient(90deg, var(--c), var(--c2, var(--c)));
  transform-origin: left;
  animation: growBar 1.25s .12s cubic-bezier(.22, 1, .36, 1) both;
  position: relative;
}
.bench-fill::after {
  content: "";
  position: absolute;
  inset: 0;
  background: linear-gradient(90deg, transparent, rgba(255, 255, 255, .32), transparent);
  animation: barShimmer 2.8s ease-in-out infinite;
}

.bench-value { font-family: var(--font-en); direction: ltr; text-align: right; color: #fff; font-size: 13px; font-weight: 700; }

.legend { display: flex; gap: 12px; flex-wrap: wrap; margin-top: 16px; padding-top: 12px; border-top: 1px solid rgba(148, 184, 255, .1); }
.legend span { display: inline-flex; align-items: center; gap: 5px; color: var(--muted-2); font-size: 10px; }
.legend i { width: 7px; height: 7px; border-radius: 2px; background: var(--c); display: inline-block; }

.err-list { display: flex; flex-direction: column; gap: 13px; margin-top: 2px; }
.err-row { display: grid; grid-template-columns: minmax(105px, 132px) minmax(0, 1fr); gap: 10px; align-items: center; }
.err-name b { display: block; color: #e7efff; font-size: 11.5px; font-weight: 800; }
.err-name small { color: var(--muted-2); font-size: 9.5px; }
.err-bars { display: flex; flex-direction: column; gap: 5px; }
.err-line { display: grid; grid-template-columns: 28px minmax(0, 1fr) 45px; align-items: center; gap: 7px; }
.err-line label { color: var(--muted-2); font-family: var(--font-en); font-size: 8.5px; font-weight: 700; direction: ltr; }
.err-line b { color: #ccd9f2; font-family: var(--font-en); direction: ltr; text-align: right; font-size: 9.5px; font-weight: 600; }
.err-track { height: 6px; border-radius: 999px; background: rgba(255, 255, 255, .055); overflow: hidden; direction: ltr; }
.err-track i { display: block; height: 100%; width: var(--w); border-radius: 999px; transform-origin: left; animation: growBar 1.1s .18s cubic-bezier(.22, 1, .36, 1) both; }
.err-track i.fpr { background: linear-gradient(90deg, #f59e0b, #fbbf24); }
.err-track i.fnr { background: linear-gradient(90deg, #3b82f6, #60a5fa); }

/* Metrics table ---------------------------------------------------- */
.table-scroll { overflow-x: auto; margin: 0 -4px; padding: 0 4px 4px; contain: inline-size; }
.metrics-table {
  width: 100%;
  min-width: 930px;
  border-collapse: separate;
  border-spacing: 0;
  direction: rtl;
  font-size: 11.5px;
}
.metrics-table th {
  padding: 9px 10px;
  color: var(--muted-2);
  font-size: 9.5px;
  font-weight: 700;
  text-align: center;
  border-bottom: 1px solid rgba(148, 184, 255, .14);
  white-space: nowrap;
}
.metrics-table th:first-child { text-align: right; }
.metrics-table td {
  padding: 11px 10px;
  color: #c9d6ef;
  text-align: center;
  border-bottom: 1px solid rgba(148, 184, 255, .07);
  white-space: nowrap;
}
.metrics-table td:first-child { text-align: right; }
.metrics-table tbody tr { transition: background .2s ease; }
.metrics-table tbody tr:hover { background: rgba(96, 165, 250, .055); }
.metrics-table tbody tr.best { background: rgba(52, 211, 153, .045); }
.metrics-table .model-cell { display: flex; align-items: center; gap: 9px; }
.metrics-table .model-cell b { display: block; color: #f2f6ff; font-size: 11.5px; font-weight: 800; }
.metrics-table .model-cell small { display: block; color: var(--muted-2); font-size: 9px; }
.metrics-table .num { font-family: var(--font-en); direction: ltr; color: #e8f0ff; }
.metrics-table .strong { color: #fff; font-weight: 700; }
.table-hint { display: none; }
.metrics-table .best-tag {
  display: inline-block;
  margin-inline-start: 5px;
  padding: 1px 6px;
  border-radius: 999px;
  background: rgba(52, 211, 153, .12);
  border: 1px solid rgba(52, 211, 153, .24);
  color: #6ee7b7;
  font-size: 8px;
  font-weight: 700;
}

/* Insights --------------------------------------------------------- */
.insights-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin-top: 15px; }
.insight-card {
  padding: 19px;
  border-radius: 19px;
  border: 1px solid var(--border);
  background: linear-gradient(160deg, rgba(17, 29, 58, .7), rgba(8, 13, 29, .9));
  transition: transform .28s ease, border-color .28s ease;
}
.insight-card:hover { transform: translateY(-4px); border-color: var(--border-strong); }
.insight-icon { width: 38px; height: 38px; display: grid; place-items: center; border-radius: 11px; background: var(--soft); border: 1px solid var(--line); font-size: 17px; margin-bottom: 10px; }
.insight-card h4 { margin: 0 0 5px; color: #f1f5ff; font-size: 14px; font-weight: 900; }
.insight-card .big { display: block; color: var(--c); font-family: var(--font-en); direction: ltr; font-size: 23px; font-weight: 700; margin: 2px 0 6px; }
.insight-card p { margin: 0; color: var(--muted); font-size: 11px; line-height: 1.8; }

/* Datasets --------------------------------------------------------- */
.dataset-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; margin-top: 4px; }
.dataset-card {
  display: block;
  padding: 18px;
  border-radius: 19px;
  border: 1px solid var(--border);
  background: linear-gradient(160deg, rgba(17, 29, 58, .72), rgba(8, 13, 29, .9));
  text-decoration: none !important;
  transition: transform .28s ease, border-color .28s ease, background .28s ease;
  position: relative;
  overflow: hidden;
}
.dataset-card::before { content: ""; position: absolute; inset: 0 0 auto; height: 2px; background: linear-gradient(90deg, transparent, var(--c), transparent); opacity: .55; }
.dataset-card:hover { transform: translateY(-4px); border-color: var(--border-strong); background: linear-gradient(160deg, rgba(22, 37, 72, .82), rgba(9, 15, 32, .94)); }
.dataset-top { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 10px; }
.dataset-icon { width: 40px; height: 40px; display: grid; place-items: center; border-radius: 12px; background: rgba(255, 255, 255, .04); border: 1px solid var(--border); font-size: 18px; }
.dataset-tag { padding: 4px 9px; border-radius: 999px; border: 1px solid var(--border); background: rgba(255, 255, 255, .03); color: var(--muted); font-size: 9.5px; font-weight: 700; }
.dataset-card h4 { margin: 0 0 4px; color: #f2f6ff; font-size: 15px; font-weight: 900; }
.dataset-card p { margin: 0 0 12px; color: var(--muted); font-size: 11px; line-height: 1.8; }
.dataset-link { display: inline-flex; align-items: center; gap: 5px; color: var(--cyan); font-size: 10.5px; font-weight: 700; }
.dataset-link .arrow { transition: transform .25s ease; }
.dataset-card:hover .dataset-link .arrow { transform: translate(3px, -3px); }

/* Timeline --------------------------------------------------------- */
.timeline { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-top: 4px; position: relative; }
.timeline-step {
  position: relative;
  padding: 17px 15px;
  border-radius: 17px;
  border: 1px solid var(--border);
  background: rgba(255, 255, 255, .018);
  transition: border-color .25s ease, transform .25s ease;
}
.timeline-step:hover { transform: translateY(-3px); border-color: var(--border-strong); }
.timeline-num {
  width: 30px;
  height: 30px;
  display: grid;
  place-items: center;
  border-radius: 50%;
  border: 1px solid rgba(96, 165, 250, .3);
  background: rgba(59, 130, 246, .1);
  color: #93c5fd;
  font-family: var(--font-en);
  font-size: 11px;
  font-weight: 700;
  margin-bottom: 9px;
}
.timeline-step h4 { margin: 0 0 4px; color: #eef4ff; font-size: 12.5px; font-weight: 800; }
.timeline-step p { margin: 0; color: var(--muted); font-size: 10.5px; line-height: 1.75; }
.timeline-step .t-icon { position: absolute; top: 16px; left: 15px; font-size: 15px; opacity: .75; }

/* Pipelines -------------------------------------------------------- */
.pipeline-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }
.pipeline-card {
  padding: 19px;
  border-radius: 19px;
  border: 1px solid var(--border);
  background: linear-gradient(160deg, rgba(17, 29, 58, .74), rgba(8, 13, 29, .92));
  transition: transform .28s ease, border-color .28s ease;
}
.pipeline-card:hover { transform: translateY(-4px); border-color: var(--border-strong); }
.pipeline-head { display: flex; align-items: flex-start; gap: 10px; margin-bottom: 13px; }
.pipeline-icon { width: 42px; height: 42px; flex: 0 0 42px; display: grid; place-items: center; border-radius: 12px; background: rgba(255, 255, 255, .04); border: 1px solid var(--line); font-size: 19px; }
.pipeline-head h4 { margin: 1px 0 2px; color: #f2f6ff; font-size: 14px; font-weight: 900; }
.pipeline-head small { display: block; color: var(--muted-2); font-size: 9.5px; line-height: 1.6; }
.pipeline-badge { margin-inline-start: auto; padding: 3px 8px; border-radius: 999px; border: 1px solid var(--line); background: var(--soft); color: var(--c); font-family: var(--font-en); font-size: 8px; font-weight: 700; letter-spacing: .8px; direction: ltr; }
.pipe-steps { display: flex; align-items: center; flex-wrap: wrap; gap: 4px; margin: 10px 0 12px; }
.pipe-step { padding: 4px 7px; border-radius: 6px; border: 1px solid rgba(148, 184, 255, .12); background: rgba(2, 6, 16, .5); color: #a9bce0; font-family: Consolas, monospace; font-size: 8.5px; direction: ltr; }
.pipe-arrow { color: #4b5f87; font-size: 9px; }
.pipe-meta { display: flex; flex-direction: column; gap: 4px; padding-top: 10px; border-top: 1px solid rgba(148, 184, 255, .09); }
.pipe-meta span { color: var(--muted-2); font-size: 9.5px; line-height: 1.6; }
.pipe-meta b { color: #b9c9e8; font-weight: 600; }
.pipe-meta code { color: #9fd8ff; font-size: 9px; }

/* Tech + tree ------------------------------------------------------ */
.tech-cloud { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 4px; }
.tech-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 8px 12px;
  border-radius: 10px;
  border: 1px solid var(--border);
  background: rgba(255, 255, 255, .025);
  color: #c6d4ee;
  font-size: 11px;
  font-weight: 600;
  transition: transform .2s ease, border-color .2s ease, background .2s ease;
}
.tech-chip:hover { transform: translateY(-2px); border-color: rgba(34, 211, 238, .3); background: rgba(34, 211, 238, .05); }

.run-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin-top: 15px; }
.run-item { display: flex; align-items: center; gap: 9px; padding: 11px 13px; border-radius: 11px; border: 1px solid var(--border); background: rgba(2, 6, 16, .5); }
.run-item span { width: 22px; height: 22px; flex: 0 0 22px; display: grid; place-items: center; border-radius: 50%; background: rgba(59, 130, 246, .15); color: #93c5fd; font-family: var(--font-en); font-size: 10px; font-weight: 700; }
.run-item code { color: #a9e0ff; font-size: 10.5px; }

.tree-card { margin-top: 15px; border: 1px solid var(--border); border-radius: 18px; overflow: hidden; background: rgba(8, 13, 29, .75); }
.tree-card summary { cursor: pointer; list-style: none; display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 15px 17px; color: #e8f0ff; font-size: 13px; font-weight: 800; user-select: none; }
.tree-card summary::-webkit-details-marker { display: none; }
.tree-card summary .summary-hint { color: var(--muted-2); font-size: 10px; font-weight: 500; }
.tree-card[open] summary { border-bottom: 1px solid rgba(148, 184, 255, .1); }
.tree-card pre { margin: 0 !important; padding: 17px !important; overflow: auto; background: rgba(2, 6, 16, .56) !important; color: #aebfe0 !important; font-size: 10.5px !important; line-height: 1.8 !important; text-align: left; }

/* Team ------------------------------------------------------------- */
.team-hero { display: flex; align-items: center; justify-content: space-between; gap: 18px; flex-wrap: wrap; margin-bottom: 15px; }
.team-hero h3 { margin: 0 0 4px; font-size: 22px; font-weight: 900; color: #fff; }
.team-hero p { margin: 0; color: var(--muted); font-size: 12px; line-height: 1.8; }
.gh-btn { display: inline-flex; align-items: center; gap: 7px; padding: 11px 17px; border-radius: 12px; text-decoration: none !important; color: #fff !important; background: linear-gradient(110deg, #1f2937, #111827); border: 1px solid rgba(148, 184, 255, .22); font-size: 12px; font-weight: 800; transition: transform .22s ease, border-color .22s ease, box-shadow .22s ease; }
.gh-btn:hover { transform: translateY(-2px); border-color: rgba(148, 184, 255, .48); box-shadow: 0 14px 30px -18px #000; }
.team-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 11px; margin-top: 4px; }
.member-card { display: flex; align-items: center; gap: 10px; padding: 12px; border-radius: 15px; border: 1px solid var(--border); background: rgba(255, 255, 255, .018); transition: transform .25s ease, border-color .25s ease, background .25s ease; text-decoration: none !important; color: inherit !important; }
.member-card:hover { transform: translateY(-3px); border-color: var(--border-strong); background: rgba(96, 165, 250, .05); }
.avatar { width: 38px; height: 38px; flex: 0 0 38px; display: grid; place-items: center; border-radius: 50%; background: linear-gradient(135deg, var(--g1), var(--g2)); color: #fff; font-family: var(--font-en); font-size: 11px; font-weight: 700; box-shadow: 0 7px 18px -10px var(--g2); }
.member-card b { display: block; color: #e8f0ff; font-family: var(--font-en); direction: ltr; text-align: left; font-size: 10.5px; font-weight: 600; line-height: 1.4; transition: color .2s ease; }
.member-card:hover b { color: #67e8f9; }
.member-card small { display: block; color: var(--muted-2); font-size: 9px; }
.member-arrow { display: inline-block; transition: transform .2s ease, color .2s ease; }
.member-card:hover .member-arrow { transform: translate(2px, -2px); color: var(--cyan); }

.disclaimer-card { display: flex; align-items: flex-start; gap: 12px; padding: 16px 18px; border-radius: 16px; border: 1px solid rgba(251, 191, 36, .22); background: rgba(251, 191, 36, .045); margin-top: 15px; }
.disclaimer-card .warn { font-size: 18px; line-height: 1.3; }
.disclaimer-card b { display: block; color: #fcd34d; font-size: 12px; margin-bottom: 3px; }
.disclaimer-card p { margin: 0; color: #d8c9a5; font-size: 10.5px; line-height: 1.8; }

/* Gallery ---------------------------------------------------------- */
.gallery-card { padding: 20px !important; }
.matrix-gallery, .charts-gallery {
  background: transparent !important;
  border: 0 !important;
}
.matrix-gallery .grid-wrap, .charts-gallery .grid-wrap { background: transparent !important; }
.matrix-gallery .icon-button-wrapper, .charts-gallery .icon-button-wrapper { background: transparent !important; padding: 0 !important; }
.matrix-gallery .icon-button, .charts-gallery .icon-button {
  background: rgba(5, 10, 22, .82) !important;
  border: 1px solid rgba(148, 184, 255, .2) !important;
  color: #cfe1ff !important;
  border-radius: 9px !important;
}
.matrix-gallery .grid-container { --grid-cols: 4 !important; --grid-rows: 1 !important; }
.charts-gallery .grid-container { --grid-cols: 3 !important; --grid-rows: 1 !important; }
.matrix-gallery .grid-container, .charts-gallery .grid-container { gap: 10px !important; }
.matrix-gallery .thumbnail-item, .charts-gallery .thumbnail-item {
  border-radius: 13px !important;
  overflow: hidden !important;
  border: 1px solid var(--border) !important;
  background: #fff !important;
  transition: transform .3s ease, border-color .3s ease, box-shadow .3s ease;
}
.matrix-gallery .thumbnail-item:hover, .charts-gallery .thumbnail-item:hover {
  transform: translateY(-3px) scale(1.012);
  border-color: var(--border-strong) !important;
  box-shadow: 0 18px 34px -20px rgba(0, 0, 0, .9);
}
.matrix-gallery .caption-label, .charts-gallery .caption-label {
  background: rgba(5, 9, 20, .88) !important;
  color: #dbe7ff !important;
  font-family: var(--font-ar) !important;
  font-size: 11px !important;
  padding: 8px 10px !important;
  backdrop-filter: blur(12px);
}

/* Footer ----------------------------------------------------------- */
.site-footer {
  margin-top: 34px;
  padding: 20px 4px 4px;
  border-top: 1px solid rgba(148, 184, 255, .12);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  flex-wrap: wrap;
  color: var(--muted-2);
  font-size: 10.5px;
}
.footer-brand { display: flex; align-items: center; gap: 9px; }
.footer-mark { width: 28px; height: 28px; display: grid; place-items: center; border-radius: 9px; border: 1px solid rgba(34, 211, 238, .25); background: rgba(34, 211, 238, .08); color: var(--cyan); font-size: 13px; }
.footer-brand b { display: block; color: #dce7fb; font-family: var(--font-en); font-size: 11px; font-weight: 700; direction: ltr; }
.footer-brand small { display: block; color: var(--muted-2); font-size: 9px; }
.footer-links { display: flex; align-items: center; gap: 9px; flex-wrap: wrap; }
.footer-links a { color: #9fc4ff !important; text-decoration: none !important; font-weight: 700; transition: color .2s ease; }
.footer-links a:hover { color: var(--cyan) !important; }

/* ------------------------------------------------------------------ */
/* Animations                                                         */
/* ------------------------------------------------------------------ */
@keyframes gradientShift {
  0% { background-position: 0% 50%; }
  100% { background-position: 300% 50%; }
}
@keyframes fadeUp {
  from { opacity: 0; transform: translateY(20px); }
  to { opacity: 1; transform: translateY(0); }
}
@keyframes floatY {
  0%, 100% { transform: translateY(0); }
  50% { transform: translateY(22px); }
}
@keyframes spinSlow { to { transform: rotate(360deg); } }
@keyframes livePulse {
  0% { box-shadow: 0 0 0 0 rgba(52, 211, 153, .65); }
  70% { box-shadow: 0 0 0 8px rgba(52, 211, 153, 0); }
  100% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0); }
}
@keyframes softPulse {
  0%, 100% { box-shadow: 0 0 0 0 rgba(96, 165, 250, .12); border-color: rgba(148, 184, 255, .18); }
  50% { box-shadow: 0 0 0 7px rgba(96, 165, 250, .04); border-color: rgba(148, 184, 255, .34); }
}
@keyframes scanSweep {
  0% { transform: translateY(-110%); }
  100% { transform: translateY(520%); }
}
@keyframes resultIn {
  from { opacity: 0; transform: translateY(10px) scale(.985); }
  to { opacity: 1; transform: translateY(0) scale(1); }
}
@keyframes growBar {
  from { transform: scaleX(0); }
  to { transform: scaleX(1); }
}
@keyframes barShimmer {
  0%, 100% { opacity: .1; }
  50% { opacity: .45; }
}
@keyframes sheen {
  from { transform: translateX(-100%); }
  to { transform: translateX(100%); }
}

/* ------------------------------------------------------------------ */
/* Responsive                                                         */
/* ------------------------------------------------------------------ */
@media (max-width: 1100px) {
  .split-grid { grid-template-columns: 1fr; }
  .pipeline-grid { grid-template-columns: 1fr; }
  .team-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

@media (max-width: 900px) {
  .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .insights-grid { grid-template-columns: 1fr; }
  .timeline { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .matrix-gallery, .charts-gallery { height: auto !important; }
  .matrix-gallery .grid-wrap, .charts-gallery .grid-wrap { height: auto !important; overflow: visible !important; }
  .matrix-gallery .grid-container { --grid-cols: 2 !important; }
  .charts-gallery .grid-container { --grid-cols: 2 !important; }
}

@media (max-width: 700px) {
  .gradio-container { padding: 12px 10px 40px !important; }
  .gradio-container .main,
  .gradio-container .wrap,
  .gradio-container .contain,
  .gradio-container .tabs,
  .gradio-container .tabitem,
  .gradio-container .column { min-width: 0 !important; }
  .hero { border-radius: 24px; }
  .hero-mini-stats > div { padding: 4px 14px; }
  .hero-mini-stats b { font-size: 18px; }
  .scan-grid { flex-direction: column; }
  .scan-grid > .column { min-width: 100% !important; }
  .dataset-grid, .kpi-grid, .team-grid, .timeline, .run-grid { grid-template-columns: 1fr; }
  .section-head { margin-top: 22px; }
  .split-grid { gap: 11px; }
  .glass-card { padding: 17px; }
  .card-head { flex-direction: column; align-items: stretch; gap: 10px; }
  .card-head .pill { align-self: flex-start; }
  .table-scroll { -webkit-overflow-scrolling: touch; scrollbar-width: thin; }
  .table-hint {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    margin-top: 8px;
    color: var(--muted-2);
    font-size: 10px;
  }
  #main-tabs .tab-container[role="tablist"] { width: 100%; justify-content: center; }
  #main-tabs button[role="tab"] { flex: 1; padding: 9px 10px !important; font-size: 12.5px !important; }
  .bench-row { grid-template-columns: 108px minmax(70px, 1fr) 52px; gap: 8px; }
  .bench-name b { font-size: 10.5px; }
  .metrics-table { min-width: 860px; }
  .charts-gallery .grid-container { --grid-cols: 1 !important; }
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: .001ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: .001ms !important;
    scroll-behavior: auto !important;
  }
}
"""


# ---------------------------------------------------------------------------
# Tiny JS: counters + hero spotlight + hero buttons that switch tabs
# ---------------------------------------------------------------------------

HEAD = r"""
<script>
(function () {
  function formatNumber(value, decimals) {
    return value.toLocaleString('en-US', {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals
    });
  }

  function animateCounter(el) {
    if (el.dataset.counted === '1') return;
    el.dataset.counted = '1';

    var target = parseFloat(el.dataset.count || '0');
    var decimals = parseInt(el.dataset.decimals || '0', 10);
    var prefix = el.dataset.prefix || '';
    var suffix = el.dataset.suffix || '';
    var duration = 1200;

    if (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      el.textContent = prefix + formatNumber(target, decimals) + suffix;
      return;
    }

    var start = null;
    function frame(now) {
      if (start === null) start = now;
      var progress = Math.min((now - start) / duration, 1);
      var eased = 1 - Math.pow(1 - progress, 3);
      var value = target * eased;
      el.textContent = prefix + formatNumber(value, decimals) + suffix;
      if (progress < 1) requestAnimationFrame(frame);
      else el.textContent = prefix + formatNumber(target, decimals) + suffix;
    }
    requestAnimationFrame(frame);
  }

  var counterObserver = null;
  if ('IntersectionObserver' in window) {
    counterObserver = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) {
          animateCounter(entry.target);
          counterObserver.unobserve(entry.target);
        }
      });
    }, { threshold: 0.35 });
  }

  function registerCounters() {
    document.querySelectorAll('[data-count]').forEach(function (el) {
      if (el.dataset.registered === '1') return;
      el.dataset.registered = '1';
      if (counterObserver) counterObserver.observe(el);
      else animateCounter(el);
    });

    var hero = document.querySelector('.hero');
    if (hero && hero.dataset.spotlight !== '1') {
      hero.dataset.spotlight = '1';
      hero.addEventListener('pointermove', function (event) {
        var rect = hero.getBoundingClientRect();
        hero.style.setProperty('--mx', (event.clientX - rect.left) + 'px');
        hero.style.setProperty('--my', (event.clientY - rect.top) + 'px');
      });
    }
  }

  document.addEventListener('click', function (event) {
    if (event.target.closest('[role="tab"]')) setTimeout(init, 180);

    var trigger = event.target.closest('[data-goto-tab]');
    if (!trigger) return;
    var wanted = trigger.getAttribute('data-goto-tab');
    var tabs = Array.prototype.slice.call(document.querySelectorAll('#main-tabs [role="tab"]'));
    var tab = tabs.find(function (item) { return item.textContent.indexOf(wanted) !== -1; });
    if (tab) tab.click();
    var container = document.getElementById('main-tabs');
    if (container) container.scrollIntoView({ behavior: 'smooth', block: 'start' });
    event.preventDefault();
  });

  function init() {
    registerCounters();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }

  var mo = new MutationObserver(function (mutations) {
    var hasElement = mutations.some(function (mutation) {
      return Array.prototype.some.call(mutation.addedNodes, function (node) {
        return node.nodeType === 1;
      });
    });
    if (!hasElement) return;
    clearTimeout(window.__deepfakeUiTimer);
    window.__deepfakeUiTimer = setTimeout(init, 120);
  });
  if (document.body) mo.observe(document.body, { childList: true, subtree: true });
  else document.addEventListener('DOMContentLoaded', function () {
    mo.observe(document.body, { childList: true, subtree: true });
  });
})();
</script>
"""


# ---------------------------------------------------------------------------
# HTML builders
# ---------------------------------------------------------------------------

def _section_head(kicker: str, title: str, desc: str, side: str = "") -> str:
    side_html = f'<span class="section-pill">{side}</span>' if side else ""
    return f"""
    <div class="section-head" dir="rtl">
      <div>
        <span class="kicker">{kicker}</span>
        <h2>{title}</h2>
        <p>{desc}</p>
      </div>
      {side_html}
    </div>
    """


def hero_html() -> str:
    return f"""
    <section class="hero" dir="rtl">
      <div class="hero-grid"></div>
      <div class="hero-spotlight"></div>
      <div class="hero-orb orb-1"></div>
      <div class="hero-orb orb-2"></div>
      <div class="hero-content">
        <span class="hero-eyebrow">
          <span class="live-dot"></span>
          نظام تحليل الوسائط بالذكاء الاصطناعي
          <span class="version">v3.0</span>
        </span>
        <h1>كاشف <span class="gradient-text">التزييف العميق</span></h1>
        <div class="hero-en">DEEPFAKE DETECTOR · MULTI-MODAL FORENSICS</div>
        <p class="hero-desc">
          منصة واحدة للتحقق من الصور والصوت والفيديو. ارفع الملف، وشاهد النتيجة
          فورًا، ثم استكشف لوحة كاملة بكل أرقام المشروع والنماذج والبيانات.
        </p>
        <div class="hero-actions">
          <a class="cta-primary" href="#main-tabs" data-goto-tab="الفحص الذكي">🚀 ابدأ الفحص الآن</a>
          <a class="cta-secondary" href="#main-tabs" data-goto-tab="لوحة المشروع">📊 استكشف لوحة الأداء</a>
        </div>
        <div class="hero-chips">
          <span class="chip">🖼️ صور · ResNet-50</span>
          <span class="chip">🔊 صوت · HistGradientBoosting</span>
          <span class="chip">🎬 فيديو · Multi-Frame CNN</span>
          <span class="chip">⚡ نتائج فورية</span>
        </div>
        <div class="hero-mini-stats">
          <div><b>3</b><span>وسائط مدعومة</span></div>
          <div><b>11,838</b><span>عينة اختبار</span></div>
          <div><b>99.39%</b><span>أفضل دقة</span></div>
          <div><b>4</b><span>مجموعات بيانات</span></div>
        </div>
      </div>
    </section>
    """


def detector_head_html() -> str:
    return _section_head(
        "SMART SCANNER",
        "اختر نوع المحتوى وابدأ الفحص",
        "ثلاثة نماذج مستقلة تعمل محليًا على جهازك: نموذج للصور، ونموذج للصوت، ونموذج للفيديو. "
        "ارفع الملف من البطاقة المناسبة ثم اضغط زر الفحص.",
        "3 محركات تحليل",
    )


def scan_card_head(icon: str, title: str, subtitle: str, tag: str) -> str:
    return f"""
    <div class="scan-head">
      <span class="scan-icon">{icon}</span>
      <div class="scan-title">
        <h3>{title}</h3>
        <p>{subtitle}</p>
      </div>
      <span class="scan-tag">{tag}</span>
    </div>
    """


def empty_result(modality: str) -> str:
    messages = {
        "image": ("🖼️", "بانتظار الصورة", "ارفع صورة ثم اضغط «افحص الصورة»"),
        "video": ("🎬", "بانتظار الفيديو", "ارفع فيديو ثم اضغط «افحص الفيديو»"),
        "audio": ("🔊", "بانتظار الملف الصوتي", "ارفع ملفًا صوتيًا ثم اضغط «افحص الصوت»"),
    }
    icon, title, hint = messages.get(modality, messages["image"])
    return f"""
    <div class="result-empty" dir="rtl">
      <span class="empty-icon">{icon}</span>
      <b>{title}</b>
      <small>{hint}</small>
    </div>
    """


def build_result(
    modality: str,
    label: str,
    elapsed: float,
    meta: str,
) -> str:
    is_fake = "fake" in label.lower()
    state = "fake" if is_fake else "real"
    verdict = "محتوى مزيف" if is_fake else "محتوى حقيقي"
    icon = "⚠️" if is_fake else "🛡️"
    desc = (
        "رصد النموذج مؤشرات تزييف قوية في هذا الملف."
        if is_fake
        else "لم يرصد النموذج مؤشرات تزييف قوية في هذا الملف."
    )
    return f"""
    <div class="result-card {state}" dir="rtl">
      <div class="result-top">
        <span class="result-icon">{icon}</span>
        <div>
          <span class="result-label">نتيجة فحص {MODALITY_AR.get(modality, modality)}</span>
          <h3 class="result-verdict">{verdict}</h3>
          <p class="result-desc">{desc}</p>
        </div>
      </div>
      <div class="result-meta">
        <span>{meta}</span>
        <span><bdi>{elapsed:.1f}s</bdi> · زمن المعالجة</span>
      </div>
    </div>
    """


def error_result(title: str, detail: str = "") -> str:
    safe_detail = ""
    if detail:
        lines = [line.strip() for line in str(detail).strip().splitlines() if line.strip()]
        short = lines[-1][:240] if lines else str(detail)[:240]
        safe_detail = _html.escape(short)
    detail_html = f'<p class="result-desc"><bdi>{safe_detail}</bdi></p>' if safe_detail else ""
    return f"""
    <div class="result-card error" dir="rtl">
      <div class="result-top">
        <span class="result-icon">!</span>
        <div>
          <span class="result-label">تعذر إكمال الفحص</span>
          <h3 class="result-verdict">{title}</h3>
          {detail_html}
        </div>
      </div>
    </div>
    """


def trust_note_html() -> str:
    return """
    <div class="trust-note" dir="rtl">
      <span>🔒</span>
      <span><b>خصوصية أولًا:</b> تتم المعالجة محليًا داخل جهازك، ولا تُرفع الملفات إلى أي خدمة خارجية.</span>
      <span>·</span>
      <span>النتائج تقديرية ولا تُعد دليلًا قاطعًا.</span>
    </div>
    """


def kpis_html() -> str:
    items = [
        ("3", "", 0, "وسائط مدعومة", "صور · صوت · فيديو", "🧩", "#22d3ee", "rgba(34,211,238,.10)", "rgba(34,211,238,.30)"),
        ("11,838", "", 0, "عينة اختبار", "موزعة على 4 نماذج", "🧪", "#a78bfa", "rgba(167,139,250,.10)", "rgba(167,139,250,.30)"),
        ("99.39", "%", 2, "أفضل دقة", "نموذج الفيديو متعدد الإطارات", "🎯", "#34d399", "rgba(52,211,153,.10)", "rgba(52,211,153,.30)"),
        ("4", "", 0, "مجموعات بيانات", "عامة + بيانات مخصصة", "🗂️", "#fbbf24", "rgba(251,191,36,.10)", "rgba(251,191,36,.30)"),
    ]
    cards = []
    for value, suffix, decimals, title, sub, icon, color, soft, border in items:
        raw = value.replace(",", "")
        cards.append(
            f"""
            <div class="kpi-card" style="--kpi:{color};--kpi-soft:{soft};--kpi-border:{border}">
              <span class="kpi-icon">{icon}</span>
              <div class="kpi-value" data-count="{raw}" data-decimals="{decimals}" data-suffix="{suffix}">{value}{suffix}</div>
              <div class="kpi-title">{title}</div>
              <div class="kpi-sub">{sub}</div>
            </div>
            """
        )
    return f'<div class="kpi-grid" dir="rtl">{"".join(cards)}</div>'


def benchmark_html() -> str:
    rows = []
    for metric in METRICS:
        rows.append(
            f"""
            <div class="bench-row">
              <div class="bench-name">
                <span class="dot" style="--c:{metric['color']}"></span>
                <div><b><bdi>{metric['model']}</bdi></b><small>{metric['modality']} · <bdi>{metric['samples']:,}</bdi> عينة</small></div>
              </div>
              <div class="bench-track">
                <span class="bench-fill" style="--w:{metric['accuracy']}%;--c:{metric['color']}"></span>
              </div>
              <div class="bench-value">{metric['accuracy']:.2f}%</div>
            </div>
            """
        )
    return f"""
    <div class="glass-card" dir="rtl">
      <div class="card-head">
        <div>
          <span class="kicker">ACCURACY BENCHMARK</span>
          <h3>مقارنة دقة النماذج</h3>
          <p>نتائج الاختبار بعد دمج البيانات العامة مع البيانات المخصصة.</p>
        </div>
        <span class="pill">Test set</span>
      </div>
      <div class="bench-list">{"".join(rows)}</div>
      <div class="legend">
        <span><i style="--c:#a78bfa"></i> فيديو</span>
        <span><i style="--c:#22d3ee"></i> صور</span>
        <span><i style="--c:#34d399"></i> صوت · HGB</span>
        <span><i style="--c:#fbbf24"></i> صوت · RF</span>
      </div>
    </div>
    """


def error_chart_html() -> str:
    scale = 15.0
    rows = []
    for metric in METRICS:
        fnr = 100.0 - metric["recall"]
        fpr_w = min(metric["fpr"] / scale * 100.0, 100.0)
        fnr_w = min(fnr / scale * 100.0, 100.0)
        rows.append(
            f"""
            <div class="err-row">
              <div class="err-name">
                <b><bdi>{metric['model']}</bdi></b>
                <small>{metric['modality']}</small>
              </div>
              <div class="err-bars">
                <div class="err-line">
                  <label>FPR</label>
                  <div class="err-track"><i class="fpr" style="--w:{fpr_w:.1f}%"></i></div>
                  <b>{metric['fpr']:.2f}%</b>
                </div>
                <div class="err-line">
                  <label>FNR</label>
                  <div class="err-track"><i class="fnr" style="--w:{fnr_w:.1f}%"></i></div>
                  <b>{fnr:.2f}%</b>
                </div>
              </div>
            </div>
            """
        )
    return f"""
    <div class="glass-card" dir="rtl">
      <div class="card-head">
        <div>
          <span class="kicker">ERROR ANALYSIS</span>
          <h3>معدلات الخطأ</h3>
          <p>FPR: تصنيف الحقيقي كمزيف · FNR: تفويت المحتوى المزيف.</p>
        </div>
        <span class="pill">0–15%</span>
      </div>
      <div class="err-list">{"".join(rows)}</div>
      <div class="legend">
        <span><i style="--c:#fbbf24"></i> False Positive Rate</span>
        <span><i style="--c:#60a5fa"></i> False Negative Rate</span>
      </div>
    </div>
    """


def overview_html() -> str:
    return f'<div class="split-grid" dir="rtl">{benchmark_html()}{error_chart_html()}</div>'


def metrics_table_html() -> str:
    rows = []
    for metric in METRICS:
        fnr = 100.0 - metric["recall"]
        best_tag = '<span class="best-tag">الأفضل</span>' if metric.get("best") else ""
        rows.append(
            f"""
            <tr class="{'best' if metric.get('best') else ''}">
              <td>
                <div class="model-cell">
                  <span class="dot" style="--c:{metric['color']}"></span>
                  <div>
                    <b><bdi>{metric['model']}</bdi> {best_tag}</b>
                    <small>{metric['modality']} · عتبة <bdi>{metric['threshold']}</bdi></small>
                  </div>
                </div>
              </td>
              <td class="num">{metric['samples']:,}</td>
              <td class="num strong">{metric['accuracy']:.2f}%</td>
              <td class="num">{metric['balanced']:.2f}%</td>
              <td class="num">{metric['precision']:.2f}%</td>
              <td class="num">{metric['recall']:.2f}%</td>
              <td class="num">{metric['f1']:.2f}%</td>
              <td class="num">{metric['fpr']:.2f}%</td>
              <td class="num">{fnr:.2f}%</td>
            </tr>
            """
        )
    return f"""
    <div class="glass-card" dir="rtl">
      <div class="card-head">
        <div>
          <span class="kicker">UNIFIED EVALUATION</span>
          <h3>المقارنة الموحدة بين الوسائط</h3>
          <p>4 نماذج · 3 وسائط · <bdi>11,838</bdi> عينة اختبار · نفس مقاييس التقييم.</p>
        </div>
        <span class="pill gold">النتائج النهائية</span>
      </div>
      <div class="table-scroll">
        <table class="metrics-table">
          <thead>
            <tr>
              <th>النموذج / الوسيط</th>
              <th>العينات</th>
              <th>الدقة</th>
              <th>الدقة المتوازنة</th>
              <th>Precision<br><small>Fake</small></th>
              <th>Recall<br><small>Fake</small></th>
              <th>F1<br><small>Fake</small></th>
              <th>FPR</th>
              <th>FNR</th>
            </tr>
          </thead>
          <tbody>{"".join(rows)}</tbody>
        </table>
      </div>
      <div class="table-hint">↔ اسحب الجدول أفقيًا لعرض كل الأعمدة</div>
    </div>
    """


def insights_html() -> str:
    return """
    <div class="insights-grid" dir="rtl">
      <div class="insight-card" style="--c:#a78bfa;--soft:rgba(167,139,250,.1);--line:rgba(167,139,250,.28)">
        <span class="insight-icon">🎬</span>
        <h4>تفوق الفيديو</h4>
        <span class="big">99.39%</span>
        <p>تجميع تنبؤات 20 إطارًا بحد ثقة 0.85 خفّض معدل تفويت التزييف إلى 0.24% فقط.</p>
      </div>
      <div class="insight-card" style="--c:#22d3ee;--soft:rgba(34,211,238,.1);--line:rgba(34,211,238,.28)">
        <span class="insight-icon">🖼️</span>
        <h4>حساسية عالية للصور</h4>
        <span class="big">98.88%</span>
        <p>ResNet-50 حقق Recall مرتفعًا على 9,967 صورة، مع FPR 7.75% بسبب ضغط الصور الحقيقية.</p>
      </div>
      <div class="insight-card" style="--c:#34d399;--soft:rgba(52,211,153,.1);--line:rgba(52,211,153,.28)">
        <span class="insight-icon">🔊</span>
        <h4>اختيار النموذج الصوتي</h4>
        <span class="big">HGB</span>
        <p>HistGradientBoosting تفوق على Random Forest: دقة 95.06% مقابل 92.13%، وأقل FPR في النظام 2.42%.</p>
      </div>
    </div>
    """


def datasets_html() -> str:
    cards = []
    for ds in DATASETS:
        cards.append(
            f"""
            <a class="dataset-card" href="{ds['url']}" target="_blank" rel="noopener" dir="rtl">
              <div class="dataset-top">
                <span class="dataset-icon">{ds['icon']}</span>
                <span class="dataset-tag">{ds['type']}</span>
              </div>
              <h4><bdi>{ds['name']}</bdi></h4>
              <p>{ds['desc']}</p>
              <span class="dataset-link">فتح على Kaggle <span class="arrow">↗</span></span>
            </a>
            """
        )
    return f'<div class="dataset-grid" dir="rtl">{"".join(cards)}</div>'


def cleaning_html() -> str:
    steps = [
        ("01", "📥", "جمع بيانات إضافية", "عينات حقيقية ومزيفة من مصادرنا الخاصة لكل وسيط."),
        ("02", "🧹", "تنظيف البيانات", "إزالة الملفات التالفة والمكررة ومنخفضة الجودة وتوحيد الصيغ."),
        ("03", "🔀", "الدمج والموازنة", "دمج البيانات العامة مع المخصصة وتقسيم Train / Val / Test."),
        ("04", "🎯", "التدريب والتقييم", "تدريب النماذج على البيانات المدمجة وقياس الأداء على اختبار مستقل."),
    ]
    items = "".join(
        f"""
        <div class="timeline-step">
          <span class="t-icon">{icon}</span>
          <span class="timeline-num">{num}</span>
          <h4>{title}</h4>
          <p>{desc}</p>
        </div>
        """
        for num, icon, title, desc in steps
    )
    return f"""
    <div class="glass-card" dir="rtl">
      <div class="card-head">
        <div>
          <span class="kicker">DATA PIPELINE</span>
          <h3>منهجية جمع وتنظيف البيانات</h3>
          <p>لم نعتمد على البيانات العامة فقط؛ أضفنا بيانات مخصصة لكل وسيط لتحسين التعميم.</p>
        </div>
        <span class="pill">4 مراحل</span>
      </div>
      <div class="timeline">{items}</div>
    </div>
    """


def pipelines_html() -> str:
    cards = []
    for model in PIPELINES:
        steps = []
        for index, step in enumerate(model["steps"]):
            if index:
                steps.append('<span class="pipe-arrow">←</span>')
            steps.append(f'<span class="pipe-step">{step}</span>')
        cards.append(
            f"""
            <div class="pipeline-card" style="--c:{model['color']};--soft:rgba(255,255,255,.03);--line:rgba(148,184,255,.15)">
              <div class="pipeline-head">
                <span class="pipeline-icon">{model['icon']}</span>
                <div>
                  <h4>{model['title']}</h4>
                  <small><bdi>{model['architecture']}</bdi></small>
                </div>
                <span class="pipeline-badge">{model['badge']}</span>
              </div>
              <div class="pipe-steps">{"".join(steps)}</div>
              <div class="pipe-meta">
                <span>Checkpoint: <code>{model['checkpoint']}</code></span>
                <span>البيانات: <b>{model['dataset']}</b></span>
                <span>{model['threshold']}</span>
              </div>
            </div>
            """
        )
    return f'<div class="pipeline-grid" dir="rtl">{"".join(cards)}</div>'


def tech_html() -> str:
    chips = "".join(f'<span class="tech-chip">{icon} {name}</span>' for name, icon in TECH_STACK)
    return f"""
    <div class="glass-card" dir="rtl">
      <div class="card-head">
        <div>
          <span class="kicker">BUILT WITH</span>
          <h3>التقنيات المستخدمة</h3>
          <p>مكتبات مفتوحة المصدر لبناء النماذج والواجهة ومعالجة الوسائط.</p>
        </div>
        <span class="pill">Open source</span>
      </div>
      <div class="tech-cloud">{chips}</div>
      <div class="run-grid">
        <div class="run-item"><span>1</span><code>pip install -r requirements.txt</code></div>
        <div class="run-item"><span>2</span><code>python app.py</code></div>
      </div>
    </div>
    """


def structure_html() -> str:
    tree = _html.escape(PROJECT_TREE)
    return f"""
    <details class="tree-card" dir="rtl">
      <summary>
        <span>📁 هيكل المشروع</span>
        <span class="summary-hint">اضغط لعرض الشجرة الكاملة</span>
      </summary>
      <pre dir="ltr">{tree}</pre>
    </details>
    """


def team_html() -> str:
    gradients = [
        ("#22d3ee", "#3b82f6"),
        ("#a78bfa", "#7c3aed"),
        ("#34d399", "#059669"),
        ("#f472b6", "#db2777"),
        ("#fbbf24", "#f97316"),
        ("#60a5fa", "#2563eb"),
    ]
    cards = []
    for index, member in enumerate(TEAM_MEMBERS):
        name = member["name"]
        github = member["github"]
        parts = name.split()
        initials = (parts[0][0] + parts[-1][0]).upper() if len(parts) > 1 else name[:2].upper()
        g1, g2 = gradients[index % len(gradients)]
        cards.append(
            f"""
            <a class="member-card" href="{github}" target="_blank" rel="noopener"
               title="فتح حساب {name} على GitHub">
              <span class="avatar" style="--g1:{g1};--g2:{g2}">{initials}</span>
              <div>
                <b>{name}</b>
                <small>GitHub · عرض الحساب <span class="member-arrow">↗</span></small>
              </div>
            </a>
            """
        )
    return f"""
    <div class="glass-card" dir="rtl">
      <div class="team-hero">
        <div>
          <h3>فريق العمل</h3>
          <p>ستة أعضاء عملوا على بناء النماذج الثلاثة، تنظيف البيانات، وتطوير واجهة الاستخدام.</p>
        </div>
        <a class="gh-btn" href="{GITHUB_URL}" target="_blank" rel="noopener">⌨️ عرض المستودع على GitHub ↗</a>
      </div>
      <div class="team-grid">{"".join(cards)}</div>
      <div class="disclaimer-card">
        <span class="warn">⚠️</span>
        <div>
          <b>إخلاء مسؤولية</b>
          <p>هذه الأداة مخصصة لأغراض البحث والتعليم. لا يوجد كاشف دقة 100%، ولا ينبغي الاعتماد على النتائج كدليل وحيد في القرارات القانونية أو الحساسة.</p>
        </div>
      </div>
    </div>
    """


def footer_html() -> str:
    return f"""
    <div class="site-footer" dir="rtl">
      <div class="footer-brand">
        <span class="footer-mark">◆</span>
        <div>
          <b>DEEPFAKE DETECTOR</b>
          <small>AI-powered media forensics · 2026</small>
        </div>
      </div>
      <div class="footer-links">
        <a href="{GITHUB_URL}" target="_blank" rel="noopener">GitHub ↗</a>
        <span>·</span>
        <a href="#main-tabs" data-goto-tab="الفحص الذكي">الفحص</a>
        <span>·</span>
        <a href="#main-tabs" data-goto-tab="لوحة المشروع">لوحة الأداء</a>
      </div>
      <span>صُنع بـ PyTorch و Gradio · النتائج تقديرية</span>
    </div>
    """


def dashboard_head_html() -> str:
    return _section_head(
        "PROJECT INTELLIGENCE",
        "لوحة المشروع الكاملة",
        "كل أرقام المشروع في مكان واحد: أداء النماذج، معدلات الخطأ، البيانات، منهجية التنظيف، خطوط التدريب، التقنيات، وفريق العمل.",
        "تقييم موحد · 11,838 عينة",
    )


def matrices_head_html() -> str:
    return _section_head(
        "CONFUSION MATRICES",
        "مصفوفات الالتباس",
        "مصفوفة مستقلة لكل نموذج توضح توزيع التنبؤات الصحيحة والخاطئة على مجموعة الاختبار.",
        "4 نماذج",
    )


def details_head_html() -> str:
    return _section_head(
        "PROJECT BREAKDOWN",
        "تفاصيل المشروع",
        "تنقّل بين النتائج الكاملة، البيانات والمنهجية، النماذج والتقنيات، وفريق العمل.",
        "4 أقسام",
    )


def datasets_head_html() -> str:
    return _section_head(
        "DATASETS",
        "مجموعات البيانات",
        "بيانات عامة من Kaggle، دُمجت مع بيانات إضافية جمعناها ونظّفناها لكل وسيط.",
        "4 مصادر عامة",
    )


def charts_head_html() -> str:
    return _section_head(
        "COMPARISON CHARTS",
        "مخططات المقارنة",
        "رسوم جاهزة من التحليل المقارن بين الوسائط الثلاثة واختبار النموذج الصوتي.",
        "3 مخططات",
    )


def models_head_html() -> str:
    return _section_head(
        "MODEL PIPELINES",
        "خطوط التدريب والتقييم",
        "سكربتات كل نموذج مرتبة بترتيب التشغيل، مع الـ checkpoint والعتبة المستخدمة في التنبؤ.",
        "3 نماذج",
    )


def _existing_items(items):
    return [(path, caption) for path, caption in items if os.path.exists(path)]


def matrix_gallery_items():
    return _existing_items(
        [
            (os.path.join(BASE_DIR, "models", "model_1", "confusion_matrix.png"), "ResNet-50 · صور · Acc 95.58%"),
            (os.path.join(BASE_DIR, "models", "model_2", "assets", "confusion_matrix_hgb.png"), "Audio HGB · Acc 95.06%"),
            (os.path.join(BASE_DIR, "models", "model_2", "assets", "confusion_matrix_rf.png"), "Audio RF · Acc 92.13%"),
            (os.path.join(BASE_DIR, "models", "model_3", "confusion_matrix.png"), "Video CNN · Acc 99.39%"),
        ]
    )


def chart_gallery_items():
    return _existing_items(
        [
            (os.path.join(BASE_DIR, "Comparison Charts", "chart1_modality_comparison.png"), "مقارنة الأداء بين الوسائط الثلاثة"),
            (os.path.join(BASE_DIR, "Comparison Charts", "chart2_audio_ablation.png"), "مقارنة HGB مع Random Forest"),
            (os.path.join(BASE_DIR, "Comparison Charts", "chart3_error_rates.png"), "تحليل FPR مقابل FNR"),
        ]
    )

