"""Train the custom CNN and the VGG16 transfer-learning model.

Usage:
    python train.py                    # train both models
    python train.py --models cnn       # train only the custom CNN
    python train.py --epochs 30

Outputs (in model/):
    custom_cnn_model.keras, vgg16_model.keras
    model_info.json  -> class names + the preprocessing each model expects,
                        read by app.py so inference always matches training.
"""

import argparse
import json
import os

import numpy as np
import tensorflow as tf
from keras import Input
from keras.applications import VGG16
from keras.callbacks import BackupAndRestore, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from keras.layers import (
    BatchNormalization, Conv2D, Dense, Dropout, GlobalAveragePooling2D, MaxPooling2D,
)
from keras.models import Model, Sequential
from keras.optimizers import Adam

# Keras 3 dropped ImageDataGenerator from the standalone `keras` package; it is
# only available through TensorFlow's legacy tf.keras. tf.keras is created
# lazily at runtime, so Pylance can't resolve it statically - hence the ignore.
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # pyright: ignore[reportMissingImports]
from sklearn.metrics import classification_report, confusion_matrix

from preprocess import IMG_SIZE, RESCALE, VGG16 as VGG16_MODE, get_preprocessing_function

# ==============================
# CONFIGURATION
# ==============================
TRAIN_DIR = "dataset/Training"
TEST_DIR = "dataset/Testing"
MODEL_DIR = "model"
INFO_PATH = os.path.join(MODEL_DIR, "model_info.json")

BATCH_SIZE = 32
SEED = 42

BACKUP_DIR = os.path.join(MODEL_DIR, "training_backup")

tf.random.set_seed(SEED)
np.random.seed(SEED)
os.makedirs(MODEL_DIR, exist_ok=True)


# ==============================
# RETRY TRANSIENT IMAGE READ ERRORS
# ==============================
# On Windows, opening an image can fail now and then (e.g. OSError Errno 22)
# while antivirus, indexing or backup software briefly locks the file. One such
# failure would otherwise kill a multi-hour training run, so retry a few times.
# ImageDataGenerator loads every image through keras' image_utils.load_img.
def _install_load_img_retry(attempts=5, delay=1.0):
    import time
    from keras.src.utils import image_utils

    original = image_utils.load_img
    if getattr(original, "_with_retry", False):
        return

    def load_img_with_retry(path, *args, **kwargs):
        for attempt in range(1, attempts + 1):
            try:
                return original(path, *args, **kwargs)
            except OSError as e:
                if attempt == attempts:
                    raise
                print(f"\n⚠️  Could not read {path} ({e}); retry {attempt}/{attempts - 1}...")
                time.sleep(delay * attempt)

    load_img_with_retry._with_retry = True
    image_utils.load_img = load_img_with_retry


_install_load_img_retry()


# ==============================
# DATA GENERATORS
# ==============================
def make_generators(preprocessing_mode):
    preprocess_fn = get_preprocessing_function(preprocessing_mode)
    flow_args = dict(
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
    )

    # Augmentation only for the training subset
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_fn,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=0.2,
    )
    # Same split, but no augmentation -> honest validation scores
    val_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_fn,
        validation_split=0.2,
    )
    test_datagen = ImageDataGenerator(preprocessing_function=preprocess_fn)

    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR, subset="training", shuffle=True, seed=SEED, **flow_args)
    val_gen = val_datagen.flow_from_directory(
        TRAIN_DIR, subset="validation", shuffle=False, **flow_args)
    # shuffle=False is required so predictions line up with test_gen.classes
    test_gen = test_datagen.flow_from_directory(
        TEST_DIR, shuffle=False, **flow_args)

    return train_gen, val_gen, test_gen


def callbacks(checkpoint_path, run_name):
    backup_dir = os.path.join(BACKUP_DIR, run_name)
    if os.path.isdir(backup_dir):
        print(f"\n🔁 Found an interrupted run in {backup_dir}: resuming from its last completed epoch.")
    return [
        # Saves full training state after every epoch. If training crashes or is
        # stopped, rerunning the same command resumes from the last finished epoch.
        # The backup is deleted automatically once training finishes.
        # (Early-stopping and checkpoint "best so far" scores restart on resume.)
        BackupAndRestore(backup_dir, double_checkpoint=True),
        ModelCheckpoint(checkpoint_path, monitor="val_loss", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
    ]


def evaluate(model, test_gen, name):
    print(f"\nEvaluating {name} on test data:")
    loss, acc = model.evaluate(test_gen, verbose=1)
    test_gen.reset()
    y_pred = np.argmax(model.predict(test_gen, verbose=1), axis=1)
    class_names = list(test_gen.class_indices.keys())
    print(classification_report(test_gen.classes, y_pred, target_names=class_names, digits=4))
    print("Confusion matrix (rows = true, cols = predicted):")
    print(confusion_matrix(test_gen.classes, y_pred))
    return {"test_accuracy": round(float(acc), 4), "test_loss": round(float(loss), 4)}


# =====================================================
# MODEL 1: CUSTOM CNN
# =====================================================
def train_custom_cnn(epochs):
    print("\n========== Training Custom CNN ==========")
    train_gen, val_gen, test_gen = make_generators(RESCALE)

    model = Sequential([
        Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
        Conv2D(32, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        Conv2D(64, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        Conv2D(128, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        Conv2D(256, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        # GlobalAveragePooling instead of Flatten: ~100x fewer dense weights,
        # far smaller model file and less overfitting
        GlobalAveragePooling2D(),
        Dense(128, activation="relu"),
        Dropout(0.5),
        Dense(train_gen.num_classes, activation="softmax"),
    ])
    model.compile(optimizer=Adam(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])

    path = os.path.join(MODEL_DIR, "custom_cnn_model.keras")
    model.fit(train_gen, validation_data=val_gen, epochs=epochs, callbacks=callbacks(path, "custom_cnn"))
    model.save(path)  # best weights restored by EarlyStopping
    print(f"✅ Custom CNN saved as {path}")

    metrics = evaluate(model, test_gen, "Custom CNN")
    return train_gen.class_indices, {
        "file": os.path.basename(path), "preprocessing": RESCALE, **metrics}


# =====================================================
# MODEL 2: VGG16 (TRANSFER LEARNING + FINE-TUNING)
# =====================================================
def train_vgg16(epochs):
    print("\n========== Training VGG16 ==========")
    train_gen, val_gen, test_gen = make_generators(VGG16_MODE)

    base = VGG16(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base.trainable = False

    x = GlobalAveragePooling2D()(base.output)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.5)(x)
    outputs = Dense(train_gen.num_classes, activation="softmax")(x)
    model = Model(inputs=base.input, outputs=outputs)

    path = os.path.join(MODEL_DIR, "vgg16_model.keras")

    # Phase 1: train only the new classifier head
    model.compile(optimizer=Adam(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_gen, validation_data=val_gen, epochs=epochs, callbacks=callbacks(path, "vgg16_head"))

    # Phase 2: fine-tune the last conv block with a small learning rate
    print("\nFine-tuning VGG16 block5...")
    for layer in base.layers:
        layer.trainable = layer.name.startswith("block5")
    model.compile(optimizer=Adam(1e-5), loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_gen, validation_data=val_gen, epochs=max(1, epochs // 2),
              callbacks=callbacks(path, "vgg16_finetune"))

    model.save(path)
    print(f"✅ VGG16 saved as {path}")

    metrics = evaluate(model, test_gen, "VGG16")
    return train_gen.class_indices, {
        "file": os.path.basename(path), "preprocessing": VGG16_MODE, **metrics}


# =====================================================
# MAIN
# =====================================================
def save_info(class_indices, model_key, model_entry):
    info = {"class_names": [], "models": {}}
    if os.path.exists(INFO_PATH):
        with open(INFO_PATH) as f:
            info = json.load(f)
    class_names = [name for name, _ in sorted(class_indices.items(), key=lambda kv: kv[1])]
    if info.get("class_names") and info["class_names"] != class_names:
        raise RuntimeError(
            f"Class order changed: {info['class_names']} -> {class_names}. "
            f"Delete {INFO_PATH} and retrain all models.")
    info["class_names"] = class_names
    info["models"][model_key] = model_entry
    with open(INFO_PATH, "w") as f:
        json.dump(info, f, indent=2)
    print(f"📝 Updated {INFO_PATH}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=["cnn", "vgg16"], default=["cnn", "vgg16"])
    parser.add_argument("--epochs", type=int, default=20,
                        help="max epochs (early stopping may end sooner)")
    args = parser.parse_args()

    if "cnn" in args.models:
        class_indices, entry = train_custom_cnn(args.epochs)
        save_info(class_indices, "custom_cnn", entry)
    if "vgg16" in args.models:
        class_indices, entry = train_vgg16(args.epochs)
        save_info(class_indices, "vgg16", entry)


if __name__ == "__main__":
    main()
