# ==========================================================
# EXACT IMAGE MODEL TEST
#
# This script checks the model's raw prediction on one
# specific image.
# ==========================================================

import os
import cv2
import numpy as np
import tensorflow as tf


# ==========================================================
# CONFIGURATION
# ==========================================================

MODEL_PATH = "saved_model/fire_detection_model.keras"

IMAGE_PATH = "dataset/train/no_fire/non_fire (11).jpg"

IMAGE_SIZE = (224, 224)


# ==========================================================
# CHECK IMAGE
# ==========================================================

print("=" * 60)
print("EXACT IMAGE TEST")
print("=" * 60)

print("\nImage:")
print(IMAGE_PATH)


if not os.path.exists(IMAGE_PATH):

    print("\nERROR: Image does not exist at this path.")

    exit()


print("\nImage found successfully.")


# ==========================================================
# LOAD MODEL
# ==========================================================

print("\nLoading model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded.")


# ==========================================================
# LOAD IMAGE
# ==========================================================

image = cv2.imread(
    IMAGE_PATH
)


if image is None:

    print("\nERROR: OpenCV could not read the image.")

    exit()


print(
    "Original image shape:",
    image.shape
)


# ==========================================================
# CONVERT BGR → RGB
# ==========================================================

image = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)


# ==========================================================
# RESIZE
# ==========================================================

image = cv2.resize(
    image,
    IMAGE_SIZE
)


# ==========================================================
# NORMALIZE
# ==========================================================

image = image.astype(
    np.float32
)

image = image / 255.0


# ==========================================================
# ADD BATCH DIMENSION
# ==========================================================

image = np.expand_dims(
    image,
    axis=0
)


# ==========================================================
# PREDICTION
# ==========================================================

raw_output = model.predict(
    image,
    verbose=0
)[0][0]


# ==========================================================
# CLASS MAPPING
#
# fire    = 0
# no_fire = 1
#
# sigmoid output:
#
# close to 0 → Fire
# close to 1 → No Fire
# ==========================================================

fire_confidence = (
    1.0 - raw_output
) * 100.0


no_fire_confidence = (
    raw_output
) * 100.0


# ==========================================================
# DISPLAY RESULTS
# ==========================================================

print("\n")
print("=" * 60)

print(
    f"Raw Model Output : {raw_output:.6f}"
)

print(
    f"Fire Confidence  : {fire_confidence:.2f}%"
)

print(
    f"No Fire Confidence: {no_fire_confidence:.2f}%"
)


if raw_output < 0.5:

    print(
        "\n🔥 MODEL PREDICTION: FIRE"
    )

else:

    print(
        "\n🟢 MODEL PREDICTION: NO FIRE"
    )


print("=" * 60)
