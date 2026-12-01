"""Shared image preprocessing for training and inference.

Keeping this in one place guarantees the Streamlit app feeds images to a
model exactly the way that model saw them during training.
"""

import numpy as np
from PIL import Image
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg16_preprocess_input

# Image size used during training
IMG_SIZE = 224

# Preprocessing modes
RESCALE = "rescale"  # pixels / 255 -> [0, 1]   (custom CNN, legacy .h5 models)
VGG16 = "vgg16"      # ImageNet mean subtraction, RGB -> BGR (fine-tuned VGG16)


def rescale(x):
    return x / 255.0


def get_preprocessing_function(mode):
    """Return a function mapping float pixel arrays in [0, 255] to model input."""
    if mode == RESCALE:
        return rescale
    if mode == VGG16:
        return vgg16_preprocess_input
    raise ValueError(f"Unknown preprocessing mode: {mode!r}")


def preprocess_image(img, mode=RESCALE):
    """
    Preprocess a single MRI image for prediction.

    `img` can be a file path, a file-like object (e.g. a Streamlit upload)
    or a PIL image. Returns an array of shape (1, IMG_SIZE, IMG_SIZE, 3).
    """
    if not isinstance(img, Image.Image):
        img = Image.open(img)

    # Same as Keras load_img: force RGB (MRIs are often grayscale) and resize
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)

    img_array = np.array(img, dtype=np.float32)  # writable copy
    img_array = get_preprocessing_function(mode)(img_array)

    # Add batch dimension -> (1, 224, 224, 3)
    return np.expand_dims(img_array, axis=0)
