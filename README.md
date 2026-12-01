# 🧠 Brain Tumor Detection using Deep Learning

The **Brain Tumor Classification System** is a **deep learning–based web application** that automatically analyses **brain MRI scans** to detect and classify brain tumors into multiple classes.

It uses **Convolutional Neural Networks (CNN)** and **VGG16 transfer learning**, deployed with **Streamlit**. Users can upload an MRI image and get:

- **Real-time tumor classification**
- **Model confidence scores**
- **Probability distribution across tumor classes**

This project demonstrates an end-to-end **machine learning production pipeline**: dataset preprocessing, model training, UI development and cloud deployment.

> ⚠️ **Disclaimer:** This project is for educational and research purposes only. It is **not** a medical device and must not be used for diagnosis.

---

## 🚀 Live Demo
👉 https://brain-tumor-detection-toshima2612.streamlit.app

---

## 📌 Problem Statement
Brain tumor diagnosis from MRI scans is a critical and time-sensitive task.  
This project aims to assist in automated tumor classification by leveraging deep learning models to classify MRI images into multiple tumor categories.

---

## 🧠 Solution Overview
- Built and trained two deep learning models:
  - Custom CNN
  - VGG16 (Transfer Learning)
- Compared performance on validation and test datasets
- Deployed trained models for real-time inference through a web interface
- Users can upload an MRI image and get predictions instantly

---

## 🧪 Tumor Classes
The model classifies MRI images into the following categories:
- Glioma Tumor
- Meningioma Tumor
- Pituitary Tumor
- No Tumor

---

## 📂 Dataset

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Kaggle): 7,023 images.

| Split    | glioma | meningioma | notumor | pituitary | total |
|----------|-------:|-----------:|--------:|----------:|------:|
| Training | 1,321  | 1,339      | 1,595   | 1,457     | 5,712 |
| Testing  | 300    | 306        | 405     | 300       | 1,311 |

The dataset is not stored in this repository. Download it and extract it so that `dataset/Training` and `dataset/Testing` exist. You only need it for training and the notebook; the app runs without it.

---

## 🛠️ Technology Stack

| Component | Tools |
|----------|--------|
| Deep Learning | TensorFlow / Keras (CNN, VGG16) |
| Data Processing | NumPy, Pillow |
| Web UI | Streamlit |
| Training Evaluation | Keras, scikit-learn, Matplotlib / Seaborn |
| Deployment | GitHub + Streamlit Cloud |
| Version Control | Git + Git LFS |

---

## 🧠 Models Implemented

### 1️⃣ Custom CNN
- Multiple convolution and pooling layers
- Fully connected classifier
- Dropout for regularization

### 2️⃣ VGG16 (Transfer Learning)
- Pretrained on ImageNet
- Frozen convolutional base
- Custom dense layers for tumor classification

Both models were evaluated, and either can be used for inference.

---

## 📊 Evaluation

Results for the included `.h5` models on the separate test set (1,311 images):

| Model      | Accuracy | Macro F1 | Glioma F1 | Meningioma F1 | No tumor F1 | Pituitary F1 |
|------------|---------:|---------:|----------:|--------------:|------------:|-------------:|
| Custom CNN | **89.6%** | 0.892   | 0.895     | 0.779         | 0.932       | 0.962        |
| VGG16      | 87.5%    | 0.865    | 0.850     | 0.750         | 0.965       | 0.895        |

Meningioma is the hardest class for both models; it's most often confused with glioma and "no tumor". The Jupyter notebook covers exploration, training curves and confusion matrices.

---

## ▶️ How to Run Locally

Requires **Python 3.10–3.13**. TensorFlow does not support Python 3.14 yet.

### 1️⃣ Clone the repository (with Git LFS for the model files)
```
git lfs install
git clone https://github.com/toshimajaiswal/brain-tumor-detection.git
cd brain-tumor-detection
```

### 2️⃣ Create and activate virtual environment
```
python -m venv venv
venv\Scripts\activate
```
(macOS/Linux: `source venv/bin/activate`)

### 3️⃣ Install dependencies
```
pip install -r requirements.txt
```
For training or the notebook, also install `pip install -r requirements-dev.txt`.

### 4️⃣ Run the Streamlit app
```
streamlit run app.py
```

---

## 🏋️ Training the Models

```
python train.py                  # both models
python train.py --models cnn     # only the custom CNN
python train.py --epochs 30      # max epochs (early stopping may stop sooner)
```

`train.py`:
- uses an 80/20 train/validation split of `Training/`, with augmentation (shear, zoom, horizontal flip) on the training subset only
- keeps the best epoch using `EarlyStopping`, `ModelCheckpoint` and `ReduceLROnPlateau`
- **Custom CNN:** 4 conv blocks with BatchNorm, then GlobalAveragePooling
- **VGG16:** frozen ImageNet base with a new head, then fine-tunes `block5` at a low learning rate, using VGG16's own `preprocess_input`
- prints a classification report and confusion matrix on the test set
- saves `model/*.keras` and `model/model_info.json` (class order and the preprocessing each model needs). The app reads this file automatically and falls back to the original `.h5` models if it isn't there.

---

## 📁 Project Structure

```
brain_tumor_detection/
├── app.py                 # Streamlit web app
├── preprocess.py          # Shared image preprocessing (training + inference)
├── train.py               # Trains both models, saves them + model/model_info.json
├── Brain Tumor.ipynb      # Exploration, training and evaluation notebook
├── requirements.txt       # App dependencies (used by Streamlit Cloud)
├── requirements-dev.txt   # Extra dependencies for training + notebook
├── model/                 # Trained models (stored with Git LFS)
│   ├── custom_cnn_model.h5
│   └── vgg16_model.h5
└── dataset/               # Not in git, download separately (see Dataset)
```

---

## 🌐 Web App Features
- MRI image upload
- Model selection (Custom CNN / VGG16)
- Multi-class tumor prediction
- Prediction confidence score and per-class probabilities
- Clean and user-friendly interface

## 🙌 Acknowledgements

This project was built as part of hands-on learning in deep learning and computer vision, focusing on real-world deployment and best engineering practices.
