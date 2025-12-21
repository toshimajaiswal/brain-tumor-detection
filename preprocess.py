import numpy as np
from tensorflow.keras.preprocessing import image

# Image size used during training
IMG_SIZE = 224


def preprocess_image(img_path):
    """
    Preprocess a single MRI image for brain tumor prediction.
    Matches training-time preprocessing:
    - Resize to 224x224
    - Normalize pixel values
    - Add batch dimension
    """

    # Load and resize image
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))

    # Convert to numpy array
    img_array = image.img_to_array(img)

    # Normalize (same as rescale=1./255 in ImageDataGenerator)
    img_array = img_array / 255.0

    # Add batch dimension -> (1, 224, 224, 3)
    img_array = np.expand_dims(img_array, axis=0)

    return img_array
