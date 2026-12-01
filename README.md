# 🧠 Brain Tumor Detection

Classifies brain MRI scans into **four classes**: **glioma**, **meningioma**, **pituitary tumor** or **no tumor**. It uses two deep-learning models:

1. **Custom CNN** built from scratch
2. **VGG16** transfer learning from ImageNet

A **Streamlit** web app lets you upload an MRI image, choose a model, and see the prediction with the probability for each class.

> ⚠️ **Disclaimer:** This project is for educational and research purposes only. It is **not** a medical device and must not be used for diagnosis.

---

## Project structure

```
brain_tumor_detection/
├── app.py               # Streamlit web app
├── preprocess.py        # Shared image preprocessing (training + inference)
├── train.py             # Trains both models, saves them + model/model_info.json
├── Brain Tumor.ipynb    # Exploration, training and evaluation notebook
├── requirements.txt
├── model/               # Trained models (stored with Git LFS)
│   ├── custom_cnn_model.h5
│   └── vgg16_model.h5
└── dataset/             # Not in git, download separately (see below)
    ├── Training/{glioma,meningioma,notumor,pituitary}/
    └── Testing/{glioma,meningioma,notumor,pituitary}/
```

## Dataset

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Kaggle): 7,023 images.

| Split    | glioma | meningioma | notumor | pituitary | total |
|----------|-------:|-----------:|--------:|----------:|------:|
| Training | 1,321  | 1,339      | 1,595   | 1,457     | 5,712 |
| Testing  | 300    | 306        | 405     | 300       | 1,311 |

Download the dataset and extract it so that `dataset/Training` and `dataset/Testing` exist. You only need it for training and the notebook; the app runs without it.

## Setup

Requires **Python 3.10–3.13**. TensorFlow does not support Python 3.14 yet.

```bash
git lfs install
git clone https://github.com/toshimajaiswal/brain-tumor-detection.git
cd brain-tumor-detection
python -m venv venv
venv\Scripts\activate          # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

## Run the app

```bash
streamlit run app.py
```

## Train the models

```bash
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

## Results (included `.h5` models, test set of 1,311 images)

| Model      | Accuracy | Macro F1 | Glioma F1 | Meningioma F1 | No tumor F1 | Pituitary F1 |
|------------|---------:|---------:|----------:|--------------:|------------:|-------------:|
| Custom CNN | **89.6%** | 0.892   | 0.895     | 0.779         | 0.932       | 0.962        |
| VGG16      | 87.5%    | 0.865    | 0.850     | 0.750         | 0.965       | 0.895        |

Meningioma is the hardest class for both models; it's most often confused with glioma and "no tumor". These numbers are for the `.h5` models in `model/`. Retraining with the improved `train.py` prints fresh results and saves them in `model/model_info.json`.

## Tech stack

TensorFlow / Keras · Streamlit · NumPy · Pillow · scikit-learn · Matplotlib / Seaborn
