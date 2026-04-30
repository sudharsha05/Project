# 🛡️ Hybrid Double DQN-LSTM Model for Intelligent Botnet Detection in Evolving Cyber Environments

![Python](https://img.shields.io/badge/Python-3.11.9-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.19.0-orange?logo=tensorflow)
![Keras](https://img.shields.io/badge/Keras-3.13.2-red?logo=keras)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40.0-ff4b4b?logo=streamlit)

## 📌 Overview

This project presents a **hybrid intelligent botnet detection framework** that combines **Long Short-Term Memory (LSTM)** networks with a **Double Deep Q-Network (Double DQN)** to detect botnet attacks in IoT environments. The system is evaluated on the **N-BaIoT dataset** and achieves an overall accuracy of **98.84%** with a weighted AUC-ROC of **0.9992**. A **SHAP-based Explainable AI (XAI)** layer is also integrated to provide transparent and interpretable classification decisions.

---

## 🎯 Key Features

- 🔁 **LSTM** captures sequential and temporal patterns in IoT network traffic
- 🤖 **Double DQN** eliminates overestimation bias for stable adaptive decision-making
- 📊 **SHAP Explainability** identifies the most influential features per prediction
- 🖥️ **Streamlit Web App** with Live Prediction, Batch Upload, and Dashboard
- ✅ Evaluated on **11 traffic classes** from **9 IoT device types**

---

## 🏗️ Project Structure

```
├── app.py                        # Streamlit web application
├── FinalHybridProject.ipynb      # Model training and evaluation notebook
├── requirements.txt              # Python dependencies
├── outputs_bundle/               # Place your trained model files here
│   ├── best_model.h5             # Best trained model weights
│   ├── hybrid_model.h5           # Full hybrid model
│   ├── label_encoder.pkl         # Label encoder
│   ├── scaler.pkl                # MinMax scaler
│   ├── variance_selector.pkl     # Variance threshold selector
│   └── meta.json                 # Model metadata and SHAP results
└── README.md
```

---

## 📂 Dataset

This project uses the **N-BaIoT Dataset** — a widely recognized benchmark for IoT botnet detection.

- 📡 **9 commercial IoT devices** (cameras, thermostats, smart plugs, etc.)
- 🦠 **2 botnet families** — Mirai and Bashlite (Gafgyt)
- 📋 **115 statistical features** extracted across 5 temporal windows
- 🏷️ **11 traffic classes** — 1 benign + 10 botnet attack variants

> **Download the dataset:** [N-BaIoT on UCI/Kaggle](https://www.kaggle.com/datasets/mkashifn/nbaiot-dataset)



## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone url
cd hybrid-ddqn-lstm-botnet-detection
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Running the Application

### Option 1 — Streamlit Web App

```bash
streamlit run app.py
```

Then open your browser at `http://localhost:8501`

### Option 2 — Training from Scratch (Notebook)

Open and run the notebook step by step:

```bash
jupyter notebook FinalHybridProject.ipynb
```

> **Note:** Training requires Google Colab or a GPU-enabled machine for best performance.

---

## 🧠 Model Architecture

```
Input (115 features)
       │
  ┌────▼─────┐
  │  LSTM-1  │  128 units + Dropout(0.3) + BatchNorm
  └────┬─────┘
  ┌────▼─────┐
  │  LSTM-2  │  64 units + Dropout(0.3) + BatchNorm
  └────┬─────┘
  ┌────▼──────────┐
  │ Dense Embed   │  64 units, ReLU  →  RL State Vector
  └────┬──────────┘
  ┌────▼──────────────────┐
  │   Double DQN Agent    │
  │  Online Q-Network     │  Action Selection
  │  Target Q-Network     │  Q-Value Evaluation
  └────┬──────────────────┘
  ┌────▼──────┐
  │ Softmax   │  11-class Output
  └───────────┘
       │
  ┌────▼──────┐
  │ SHAP XAI  │  Post-hoc Feature Attribution
  └───────────┘
```

---

## 📊 Results

| Metric | Score |
|---|---|
| Overall Accuracy | **98.84%** |
| Macro Precision | **98.61%** |
| Macro Recall | **98.84%** |
| Macro F1-Score | **98.55%** |
| Weighted AUC-ROC | **0.9992** |

### Comparative Analysis

| Model | Accuracy |
|---|---|
| Random Forest | 91.20% |
| Support Vector Machine | 89.40% |
| Standard CNN | 93.50% |
| Standalone LSTM | 89.87% |
| CNN-LSTM Hybrid | 95.30% |
| Standard Deep DQN | 89.25% |
| LSTM + Standard DQN | 94.60% |
| **Hybrid DDQN+LSTM (Ours)** | **98.84%** |

---

## 🖥️ Web Application Pages

| Page | Description |
|---|---|
| 📊 Dashboard | Model overview, KPI metrics, architecture summary |
| 🔍 Live Prediction | Single-row prediction with SHAP explanation |
| 📁 Batch Upload | Upload CSV file for bulk predictions |

---

## 📦 Required Output Files

Before running the app, place the following files inside the `outputs_bundle/` folder:

| File | Description |
|---|---|
| `best_model.h5` | Best trained Keras model |
| `hybrid_model.h5` | Full hybrid model |
| `label_encoder.pkl` | Sklearn LabelEncoder |
| `scaler.pkl` | MinMaxScaler |
| `variance_selector.pkl` | VarianceThreshold selector |
| `meta.json` | Metadata, class names, SHAP values |

> These files are generated automatically after running `FinalHybridProject.ipynb`.

---

## 🔧 Requirements

```
numpy==2.0.2
tensorflow==2.19.0
keras==3.13.2
scikit-learn==1.6.1
pandas==2.2.2
matplotlib==3.10.0
seaborn==0.13.2
shap==0.51.0
imbalanced-learn==0.14.1
h5py==3.16.0
joblib==1.5.3
streamlit==1.40.0
Pillow==10.4.0
```

---

## 👨‍💻 Authors


**Name : Sudharsanam P**

**Guide:** Dr. B. Ananth, Assistant Professor
**Department:** Information Technology
**Institution:** Sri Manakula Vinayagar Engineering College, Puducherry

---

## 📄 Publication

- **Conference Paper:** International Conference on Artificial Intelligence and Secure Data Analytics (ICAISDA-2025), Puducherry Technological University
- **Journal:** Gongcheng Kexue Yu Jishu / Advanced Engineering Science *(Scopus)* 

---


