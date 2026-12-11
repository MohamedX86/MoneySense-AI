
# 💰 MoneySense AI

### AI-Powered Egyptian Currency Recognition & Financial Accessibility Assistant

![Python](https://img.shields.io/badge/Python-3.10-blue)
![YOLO11n](https://img.shields.io/badge/Model-YOLO11n-6600CC)
![Streamlit](https://img.shields.io/badge/Framework-Streamlit-FF4B4B)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-Computer%20Vision-orange)
![mAP50](https://img.shields.io/badge/mAP%4050-97.96%25-brightgreen)

---

## 📖 Project Overview

MoneySense AI is an intelligent financial accessibility assistant designed to empower blind and visually impaired individuals to manage everyday cash transactions more independently.

The system combines Deep Learning, Computer Vision, Object Detection, and Arabic Voice Assistance to recognize Egyptian currency, calculate monetary totals, and verify returned change.

---

## 🎯 Project Objectives

- Improve financial independence for visually impaired individuals.
- Automatically detect and recognize Egyptian currency.
- Calculate the total value of multiple currency items.
- Reduce cash transaction errors.
- Provide Arabic voice assistance.
- Support accessible financial management.

---

## ✨ Key Features

### 📷 Currency Scanner

- Camera-based currency recognition.
- Multiple image uploads.
- Multiple currency detection.
- Bounding box visualization.
- AI confidence scores.
- Manual detection correction.
- Automatic currency total calculation.

### 🛒 Purchase Assistant

- Manual purchase price input.
- Arabic voice input.
- Automatic change calculation.
- Insufficient funds detection.
- Returned change recognition.
- Shortage and excess detection.

### 🔊 Arabic Voice Assistant

- Arabic Speech-to-Text.
- Arabic Text-to-Speech.
- Spoken currency totals.
- Audio feedback for financial transactions.

### 📊 Financial Management

- Transaction history.
- Financial dashboard.
- Purchase activity visualization.
- Transaction verification statistics.
- CSV data export.

---

## 🧠 Deep Learning Model

The system uses a pretrained YOLO11n object detection model fine-tuned on an Egyptian currency dataset containing 13 currency classes.

### Training Configuration

| Parameter | Value |
|---|---|
| Model | YOLO11n |
| Training Epochs | 50 |
| Image Size | 640 |
| Batch Size | 8 |
| Early Stopping Patience | 15 |
| Optimizer | Auto |
| Transfer Learning | Enabled |
| Training Device | GPU |

---

## 📈 Model Performance

### Final Test Evaluation

| Evaluation Metric | Result |
|---|---:|
| Precision | 96.39% |
| Recall | 95.60% |
| mAP@50 | **97.96%** |
| mAP@50–95 | 89.47% |

The model demonstrates strong Egyptian currency detection performance on the evaluated test dataset.

> mAP@50 represents object detection performance, not conventional classification accuracy. Some rare currency classes have limited test coverage.

---

## 🗂️ Dataset

The dataset contains 13 Egyptian currency classes with YOLO-format bounding box annotations.

### Original Dataset Audit

| Dataset Split | Images |
|---|---:|
| Training | 6,195 |
| Validation | 391 |
| Testing | 274 |
| Total | 6,860 |

### Data Preparation

- Dataset integrity auditing.
- Empty annotation review.
- Invalid annotation validation.
- Bounding box coordinate validation.
- Training dataset preparation.
- YOLO configuration generation.

---

## ⚙️ System Workflow

```mermaid
flowchart TD
    A[Camera or Image Upload] --> B[Image Preprocessing]
    B --> C[YOLO11n Model]
    C --> D[Currency Detection]
    D --> E[Class and Confidence]
    E --> F[Currency Value Mapping]
    F --> G[Total Amount Calculation]
    G --> H[Arabic Voice Assistance]
    G --> I[Purchase Assistant]
    I --> J[Change Verification]
    J --> K[Transaction History]
    K --> L[Financial Dashboard]
```

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core Programming |
| YOLO11n | Object Detection |
| Ultralytics | Model Training and Evaluation |
| PyTorch | Deep Learning |
| Streamlit | Web Application |
| NumPy | Numerical Processing |
| Pillow | Image Processing |
| Pandas | Financial Data Analysis |
| SpeechRecognition | Arabic Speech Recognition |
| gTTS | Arabic Text-to-Speech |
| CSV | Transaction Storage |

---

## 📁 Project Structure

```text
MoneySense-AI/
├── app.py
├── train_model.py
├── evaluate_model.py
├── currency_values.py
├── audit_dataset.py
├── analyze_class_images.py
├── prepare_training.py
├── prepare_review.py
├── diagnose_annotations.py
├── review_empty_labels.py
├── classes.txt
├── yolov11n.pt
├── data/
├── models/
├── runs/
├── results/
├── documentation/
└── README.md
```

---

## 🚀 Installation & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/MohamedX86/MoneySense-AI.git
cd MoneySense-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment (Windows)

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install streamlit ultralytics torch torchvision pandas numpy pillow gTTS SpeechRecognition pyyaml
```

### 5. Configure the Trained Model

Ensure that the trained best.pt checkpoint is available at the model path specified in app.py.

### 6. Run the Application

```bash
python -m streamlit run app.py
```

---

## 🔬 Model Training

After configuring the dataset:

```bash
python prepare_training.py
python train_model.py
```

## 📊 Model Evaluation

```bash
python evaluate_model.py
```

---

## 👥 Development Team

The project is organized into six technical areas:

| Member | Responsibility |
|---|---|
| Member 01 | Dataset Collection & Analysis |
| Member 02 | Data Preprocessing |
| Member 03 | Model Evaluation |
| Member 04 | Application Development & AI Integration |
| Member 05 | Voice Assistant & Financial Management |
| Member 06 | Deep Learning Model & Training |

---

## 🔮 Future Improvements

- Expand rare currency classes.
- Improve recognition under challenging lighting conditions.
- Develop a native mobile application.
- Support offline voice assistance.
- Conduct accessibility and usability testing.
- Optimize real-time inference performance.

---

## 📚 References

- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/)
- [Ultralytics Performance Metrics](https://docs.ultralytics.com/guides/yolo-performance-metrics/)
- [PyTorch](https://pytorch.org/)
- [Streamlit](https://streamlit.io/)

---

## ⚠️ Disclaimer

MoneySense AI is an academic assistive technology prototype. Detection results may contain errors and should be verified before completing financial transactions. Internet connectivity is required for the current Arabic voice services.

---

<p align="center">
  <strong>MoneySense AI</strong><br>
  Empowering Financial Independence Through Artificial Intelligence.
</p>
