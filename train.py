import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.applications import VGG16
from tensorflow.keras.optimizers import Adam

# ==============================
# CONFIGURATION
# ==============================
TRAIN_DIR = "dataset/Training"
TEST_DIR = "dataset/Testing"

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20

os.makedirs("model", exist_ok=True)

# ==============================
# DATA GENERATORS
# ==============================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training"
)

val_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation"
)

test_datagen = ImageDataGenerator(rescale=1./255)
test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

NUM_CLASSES = train_generator.num_classes

print("\nClass indices:", train_generator.class_indices)

# =====================================================
# MODEL 1: CUSTOM CNN
# =====================================================
print("\nTraining Custom CNN...")

custom_cnn = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(NUM_CLASSES, activation='softmax')
])

custom_cnn.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

custom_cnn.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS
)

print("\nEvaluating Custom CNN on test data:")
custom_cnn.evaluate(test_generator)

custom_cnn.save("model/custom_cnn_model.h5")
print("✅ Custom CNN saved as model/custom_cnn_model.h5")

# =====================================================
# MODEL 2: VGG16 (TRANSFER LEARNING)
# =====================================================
print("\nTraining VGG16 model...")

vgg_base = VGG16(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

for layer in vgg_base.layers:
    layer.trainable = False

x = Flatten()(vgg_base.output)
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)
outputs = Dense(NUM_CLASSES, activation="softmax")(x)

vgg_model = Model(inputs=vgg_base.input, outputs=outputs)

vgg_model.compile(
    optimizer=Adam(),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

vgg_model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS
)

print("\nEvaluating VGG16 on test data:")
vgg_model.evaluate(test_generator)

vgg_model.save("model/vgg16_model.h5")
print("✅ VGG16 model saved as model/vgg16_model.h5")
