# 🕵️ AI Deepfake Detector

A multi-modal deepfake detection system that verifies whether **images**, **audio**, and **videos** are real or AI-generated/manipulated. The project is built from **three independent models**, one for each media type, all served through a single user interface (`app.py`).

> Each model was **not** trained only on the public datasets. For all three models, we also **collected our own additional data, cleaned it, and trained the models on the combined result** to improve generalization on real-world samples.

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Project Structure](#-project-structure)
- [Models](#-models)
  - [Model 1 – Image](#model-1--image-deepfake-detection)
  - [Model 2 – Audio](#model-2--audio-deepfake-detection)
  - [Model 3 – Video](#model-3--video-deepfake-detection)
- [Datasets](#-datasets)
- [Confusion Matrices](#-confusion-matrices)
- [Installation](#-installation)
- [Requirements File](#-requirements-file)
- [Running the App](#-running-the-app)
- [Training & Evaluation](#-training--evaluation)
- [Git LFS Note](#-git-lfs-note)
- [Contributors](#-contributors)

---

## 🔎 Overview

| Model | Media Type | Task | Main Approach |
|-------|-----------|------|---------------|
| **Model 1** | 🖼️ Image | Real vs. Fake | Deep CNN (ResNet-50) fine-tuned on image data |
| **Model 2** | 🔊 Audio | Real vs. Fake | Audio feature extraction + Random Forest / HistGradientBoosting |
| **Model 3** | 🎬 Video | Real vs. Fake | Deep learning model trained on cleaned video-frame data |

---

## 📂 Project Structure

```
AI-Deepfake-detector/
│
├── app.py                      # ▶️ Main entry point – predictions + Gradio layout
├── ui.py                       # 🎨 Theme, CSS animations, and dashboard content
├── requirements.txt            # Root dependency file (Gradio 6)
├── README.md
├── .gitattributes              # Git LFS tracking rules (.pt checkpoints)
├── .gitignore
├── Comparison Charts/          # 📊 Cross-model comparison charts
│
└── models/
    │
    ├── model_1/                # 🖼️ Image model
    │   ├── 01_prepare_data.py
    │   ├── 02_train.py
    │   ├── 03_evaluate.py
    │   ├── 04_error_analysis.py
    │   ├── 05_predict_folder.py
    │   ├── 06_confusion_matrix.py
    │   ├── best_resnet50_dd_only.pt   # Trained checkpoint (Git LFS)
    │   └── confusion_matrix.png
    │
    ├── model_2/                # 🔊 Audio model
    │   ├── assets/
    │   │   ├── confusion_matrix_hgb.png
    │   │   ├── confusion_matrix_rf.png
    │   │   └── final_audio_deepfake_model.joblib   # Trained model
    │   ├── features.py         # Audio feature extraction
    │   ├── prepare_data.py
    │   ├── train.py
    │   ├── evaluate.py
    │   ├── predict.py
    │   └── requirements.txt
    │
    └── model_3/                # 🎬 Video model
        ├── clean_data.py
        ├── train.py
        ├── evaluate.py
        ├── model.pt            # Trained checkpoint (Git LFS)
        ├── report.txt          # Evaluation report
        └── confusion_matrix.png
```

### ⭐ `app.py` & `ui.py` – The Interface

`app.py` is the entry point: it loads the three trained models, runs image/audio/video predictions, and builds the Gradio layout. `ui.py` holds the visual layer — the dark glassmorphism theme, CSS animations, Arabic copy, and the HTML builders for the project dashboard.

The interface has two main tabs:

- **🔍 الفحص الذكي (Smart Scanner):** upload an image, audio clip, or video and get a real/fake verdict with the processing time.
- **📊 لوحة المشروع (Project Dashboard):** all project details in one place — a unified metrics table, accuracy/error charts, confusion matrices, datasets, data-cleaning methodology, training pipelines, tech stack, project tree, and team.

To start the interface, just run `app.py` (see [Running the App](#-running-the-app)).

---

## 🧠 Models

### Model 1 – Image Deepfake Detection

- **Input:** Face/image files
- **Architecture:** ResNet-50 (fine-tuned) – checkpoint: `best_resnet50_dd_only.pt`
- **Data:** DeepDetect-2025 dataset **+ our own collected & cleaned images**
- **Pipeline** (scripts are numbered in execution order):
  1. `01_prepare_data.py` – prepare/merge/split the data
  2. `02_train.py` – train the model
  3. `03_evaluate.py` – evaluate on the test set
  4. `04_error_analysis.py` – inspect misclassified samples
  5. `05_predict_folder.py` – run predictions on a whole folder of images
  6. `06_confusion_matrix.py` – generate the confusion matrix

### Model 2 – Audio Deepfake Detection

- **Input:** Audio clips
- **Approach:** Hand-crafted audio features (`features.py`) fed into classical ML classifiers:
  - **Random Forest (RF)**
  - **HistGradientBoosting (HGB)**
- **Final model:** `assets/final_audio_deepfake_model.joblib`
- **Data:** Audio Deepfake Detection dataset **+ our own collected & cleaned audio**
- **Pipeline:** `prepare_data.py` → `train.py` → `evaluate.py` → `predict.py`

### Model 3 – Video Deepfake Detection

- **Input:** Video files
- **Checkpoint:** `model.pt`
- **Data:** Celeb-DF v2 and the DeepFake Detection Challenge (DFDC) **+ our own collected & cleaned videos**
- **Pipeline:** `clean_data.py` → `train.py` → `evaluate.py`
- **Results summary:** see `report.txt`

---

## 📊 Datasets

| Model | Public Dataset(s) | Link |
|-------|-------------------|------|
| 🖼️ Model 1 (Image) | DeepDetect-2025 | [Kaggle](https://www.kaggle.com/datasets/ayushmandatta1/deepdetect-2025) |
| 🔊 Model 2 (Audio) | Audio Deepfake Detection Dataset | [Kaggle](https://www.kaggle.com/datasets/adarshsingh0903/audio-deepfake-detection-dataset) |
| 🎬 Model 3 (Video) | Celeb-DF v2 | [Kaggle](https://www.kaggle.com/datasets/reubensuju/celeb-df-v2) |
| 🎬 Model 3 (Video) | Deepfake Detection Challenge (DFDC) | [Kaggle Competition](https://www.kaggle.com/competitions/deepfake-detection-challenge/overview) |

### 🧹 Custom Data Collection & Cleaning

Relying only on ready-made datasets often leads to models that fail on real-world samples. So, for **every** model we:

1. **Collected** additional real and fake samples from our own sources.
2. **Cleaned** the data (removing corrupted/duplicate/mislabeled/low-quality files and standardizing formats).
3. **Merged** it with the public datasets.
4. **Trained** each model on the combined, cleaned dataset.

---

## 📈 Confusion Matrices

### 🖼️ Model 1 – Image

<p align="center">
  <img src="models/model_1/confusion_matrix.png" alt="Model 1 Confusion Matrix" width="500"/>
</p>

### 🔊 Model 2 – Audio

| Random Forest | HistGradientBoosting |
|:---:|:---:|
| <img src="models/model_2/assets/confusion_matrix_rf.png" alt="Model 2 RF Confusion Matrix" width="450"/> | <img src="models/model_2/assets/confusion_matrix_hgb.png" alt="Model 2 HGB Confusion Matrix" width="450"/> |

### 🎬 Model 3 – Video

<p align="center">
  <img src="models/model_3/confusion_matrix.png" alt="Model 3 Confusion Matrix" width="500"/>
</p>

---

## ⚙️ Installation

```bash
# 1. Clone the repository (Git LFS is required for the .pt checkpoints)
git lfs install
git clone https://github.com/Farahat911/AI-Deepfake-detector.git
cd AI-Deepfake-detector

# 2. (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

> For GPU acceleration, install the CUDA build of PyTorch first, following the instructions at [pytorch.org](https://pytorch.org/get-started/locally/), then install the remaining requirements.

---

## 📦 Requirements File

All project dependencies are declared in the root [`requirements.txt`](requirements.txt). One install command covers the Gradio interface (`app.py`) and the training/evaluation scripts of all three models:

```bash
pip install -r requirements.txt
```

| Category | Packages | Used by |
|----------|----------|---------|
| Data & classical ML | `numpy`, `pandas`, `scikit-learn`, `joblib`, `matplotlib` | All models |
| Web interface | `gradio` (v6+) | `app.py`, `ui.py` |
| Deep learning | `torch`, `torchvision` | Models 1 & 3, `app.py` |
| Image / video processing | `Pillow`, `opencv-python` | Models 1 & 3, `app.py` |
| Audio processing | `librosa`, `soundfile` | Model 2 |
| Dataset download | `kagglehub` | Model 1 data preparation |

**Notes:**

- **Python version:** Python **3.10 – 3.12** is recommended for the best PyTorch compatibility.
- **Gradio 6:** the interface uses Gradio 6 APIs (`theme`, `css`, and `head` are passed to `launch()`), so install with `gradio>=6.0.0`.
- **GPU support:** for NVIDIA GPU acceleration, install the CUDA build of `torch` and `torchvision` from [pytorch.org](https://pytorch.org/get-started/locally/) before running the requirements install. The default install works on CPU.
- **Audio-only setup:** `models/model_2/requirements.txt` is kept as a lightweight requirements file if you only want to work on the audio model.
- **Updating dependencies:** after adding a new package to the code, add it to `requirements.txt` with a minimum version (for example `package>=1.2.0`).

---

## ▶️ Running the App

The interface is launched from **`app.py`**:

```bash
python app.py
```

Then open the local URL printed in the terminal. Upload an image, audio clip, or video in the **🔍 الفحص الذكي** tab and press the scan button; the result card shows the verdict and processing time. The **📊 لوحة المشروع** tab contains the full project dashboard (metrics, charts, datasets, pipelines, and team). Predictions run locally, and models are loaded lazily on first use.

---

## 🏋️ Training & Evaluation

### Model 1 (Image)
```bash
cd models/model_1
python 01_prepare_data.py
python 02_train.py
python 03_evaluate.py
python 04_error_analysis.py
python 05_predict_folder.py
python 06_confusion_matrix.py
```

### Model 2 (Audio)
```bash
cd models/model_2
python prepare_data.py
python train.py
python evaluate.py
python predict.py
```

### Model 3 (Video)
```bash
cd models/model_3
python clean_data.py
python train.py
python evaluate.py
```

---

# 📊 Cross-Modality Deepfake Detection Comparison

A comprehensive evaluation and comparison of the three deepfake detection models across different data modalities (**Image**, **Audio**, and **Video**) using unified performance metrics.

---

## 1. Unified Performance Summary

| Modality | Model / Algorithm | Test Samples | Accuracy | Balanced Acc | Precision (Fake) | Recall (Fake) | F1-Score (Fake) | FPR (Real→Fake) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Image** | ResNet50 (`th=0.50`) | 9,967 | **95.58%** | 95.56% | 92.77% | 98.88% | **95.73%** | 7.75% |
| **Audio (Best)** | HistGradientBoosting | 890 | **95.06%** | 95.00% | 97.34% | 92.41% | **94.81%** | 2.42% |
| **Audio (Baseline)** | Random Forest | 890 | **92.13%** | 92.04% | 95.74% | 87.82% | **91.61%** | 3.74% |
| **Video** | Multi-Frame CNN (`th=0.85`) | 981 | **99.39%** | 98.39% | 99.53% | 99.76% | **99.65%** | 2.99% |

---

## 2. Visual Charts & Analysis

### A. Cross-Modality Performance Comparison
![Cross-Modality Performance](Comparison%20Charts/chart1_modality_comparison.png)


### B. Audio Classifier Selection (HistGradientBoosting vs. Random Forest)
![Audio Classifier Selection](Comparison%20Charts/chart2_audio_ablation.png)

### C. Error Rate Analysis (FPR vs. FNR)
![Error Rate Analysis](Comparison%20Charts/chart3_error_rates.png)

---

## 3. Key Findings & Conclusions
* **Video Superiority (99.39% Accuracy):** The video model aggregates predictions across **20 sampled frames** (`top-25% mean`) at a high confidence threshold (`0.85`), minimizing individual frame errors and achieving the lowest False Negative Rate (`FNR = 0.24%`).
* **High Image Sensitivity (98.88% Recall):** `ResNet50` successfully detected the vast majority of manipulated images across a large test set of 9,967 samples, with a slightly higher `FPR` due to compression artifacts in real images.
* **Audio Model Selection:** `HistGradientBoosting` outperformed `Random Forest` in overall accuracy (95.06% vs. 92.13%) and achieved the lowest False Positive Rate (`FPR = 2.42%`) across the entire system.

---

---

## **Classical Machine Learning Algorithms Benchmark (Audio Dataset)**

Evaluation of the five classical machine learning classifiers on the extracted audio features (`4,447` total samples, `890` test samples using an 80/20 stratified split with `StandardScaler`).

| Rank | Algorithm | Accuracy | Balanced Acc | Precision (Fake) | Recall (Fake) | F1-Score (Fake) | FPR | FNR |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **SVM (RBF Kernel)** | **96.97%** | 96.96% | 97.22% | 96.55% | **96.89%** | 2.64% | 3.45% |
| **2** | **Random Forest** | **96.52%** | 96.51% | 96.76% | 96.09% | **96.42%** | 3.08% | 3.91% |
| **3** | **Logistic Regression** | **89.78%** | 89.69% | 92.57% | 85.98% | **89.15%** | 6.59% | 14.02% |
| **4** | **KNN (`k=5`)** | **89.78%** | 89.54% | 100.00% | 79.08% | **88.32%** | 0.00% | 20.92% |
| **5** | **Decision Tree** | **88.09%** | 88.07% | 88.17% | 87.36% | **87.76%** | 11.21% | 12.64% |

### **Visual Comparison & Confusion Matrices**

<p align="center">
  <img src="classical_5_models/classical_5_models_comparison.png" alt="Classical 5 Models Comparison" width="85%">
</p>

<p align="center">
  <img src="classical_5_models/classical_5confusion_matrices.png" alt="Classical 5 Confusion Matrices" width="95%">
</p>

### **Key Analytical Takeaways**
* **Top Performers (`SVM` & `Random Forest`):** Non-linear models achieved the highest performance, with **SVM (RBF)** reaching **96.97% accuracy** and **96.89% F1-score**, closely followed by **Random Forest** at **96.52%**, demonstrating that audio deepfake features require non-linear decision boundaries.
* **Linear & Distance-Based Limitations (`Logistic Regression` & `KNN`):** Both tied at **89.78% accuracy**. Notably, **KNN** achieved **100% precision** (0% false positives on real audio) but suffered from a high false negative rate (**20.92% FNR**), missing a fifth of fake samples.
* **Single Tree Overfitting (`Decision Tree`):** Scored the lowest (**88.09%**) with the highest false positive rate (**11.21%**), confirming why ensemble methods like Random Forest (+8.43% gain) are essential.

---

## 📦 Git LFS Note

Large trained checkpoints (`*.pt`) are stored with **Git LFS**. If you clone without Git LFS installed, those files will only be small pointer files. Run:

```bash
git lfs install
git lfs pull
```

---

## 👥 Contributors

Thanks to everyone who contributed to this project:

| # | Name |
|:-:|------|
| 1 | **Mohammed Farahat** |
| 2 | **Ganna Ragab** |
| 3 | **Amir Eltoni** |
| 4 | **Ahmed Hossam** |
| 5 | **Aya Ahmed** |
| 6 | **Hassan Ahmed** |

See the [Contributors](../../graphs/contributors) page for the full list on GitHub.

---

## ⚠️ Disclaimer

This tool is for research and educational purposes. No detector is 100% accurate, so results should not be used as the sole evidence in legal or high-stakes decisions.
