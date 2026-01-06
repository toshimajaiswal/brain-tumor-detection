# 🧠 Brain Tumor Detection using Deep Learning

The **Brain Tumor Classification System** is a **deep learning–based web application** designed to assist in the automated analysis of **brain MRI scans** for **multi-class braintumor detection and classification**.

It uses **Convolutional Neural Networks (CNN)** and **VGG16 transfer learning**, and is deployed via **Streamlit**, where the system allows users to upload MRI images and receive:

- **Real-time tumor classification**
- **Model confidence scores**
- **Probability distribution across tumor classes**

This project demonstrates an end-to-end **machine learning production pipeline** — from dataset preprocessing and model training to UI development and cloud deployment.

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

## 🛠️ Technology Stack

| Component | Tools |
|----------|--------|
| Deep Learning | TensorFlow (CNN) |
| Data Processing | NumPy, PIL |
| Visualization UI | Streamlit |
| Training Evaluation | Keras |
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
Models were evaluated using:
- Accuracy on validation data
- Accuracy on a separate test dataset

Detailed training and evaluation results are available in the Jupyter notebook.

---

## ▶️ How to Run Locally

### 1️⃣ Clone the repository
```
git clone https://github.com/your-username/brain-tumor-detection.git
cd brain-tumor-detection
```

### 2️⃣ Create and activate virtual environment
```
python -m venv venv
venv\Scripts\activate
```

### 3️⃣ Install dependencies
```
pip install -r requirements.txt
```

### 4️⃣ Run the Streamlit app
```
streamlit run app.py
```

## 🌐 Web App Features
- MRI image upload
- Model selection (Custom CNN / VGG16)
- Multi-class tumor prediction
- Prediction confidence score
- Clean and user-friendly interface

## 🙌 Acknowledgements

This project was built as part of hands-on learning in deep learning and computer vision, focusing on real-world deployment and best engineering practices.



