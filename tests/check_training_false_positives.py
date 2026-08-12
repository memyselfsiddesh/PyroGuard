# ==========================================================
# CHECK TRAINING FALSE POSITIVES
#
# Finds NO FIRE training images that the CNN predicts
# as FIRE.
#
# ==========================================================

import os
import cv2
import numpy as np
import tensorflow as tf


# ==========================================================
# CONFIGURATION
# ==========================================================

MODEL_PATH = "saved_model/fire_detection_model.keras"

FOLDER_PATH = "dataset/train/no_fire"

IMAGE_SIZE = (224, 224)

# Fire confidence threshold
THRESHOLD = 50.0


# ==========================================================
# LOAD MODEL
# ==========================================================

print("=" * 60)
print("CHECKING NO-FIRE TRAINING IMAGES")
print("=" * 60)

print("\nLoading model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully.")


# ==========================================================
# GET IMAGE FILES
# ==========================================================

valid_extensions = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
)


image_files = [

    f

    for f in os.listdir(FOLDER_PATH)

    if f.lower().endswith(valid_extensions)

]


print(
    f"\nFound {len(image_files)} no-fire training images."
)


# ==========================================================
# RESULTS
# ==========================================================

false_positives = []

correct_predictions = []


# ==========================================================
# PROCESS EACH IMAGE
# ==========================================================

for index, filename in enumerate(
    image_files,
    start=1
):

    image_path = os.path.join(
        FOLDER_PATH,
        filename
    )


    # ------------------------------------------------------
    # Read image
    # ------------------------------------------------------

    image = cv2.imread(
        image_path
    )


    if image is None:

        continue


    # ------------------------------------------------------
    # BGR → RGB
    # ------------------------------------------------------

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )


    # ------------------------------------------------------
    # Resize
    # ------------------------------------------------------

    image = cv2.resize(
        image,
        IMAGE_SIZE
    )


    # ------------------------------------------------------
    # Normalize
    # ------------------------------------------------------

    image = image.astype(
        np.float32
    )

    image = image / 255.0


    # ------------------------------------------------------
    # Batch dimension
    # ------------------------------------------------------

    image = np.expand_dims(
        image,
        axis=0
    )


    # ------------------------------------------------------
    # Prediction
    # ------------------------------------------------------

    raw_output = model.predict(
        image,
        verbose=0
    )[0][0]


    # ------------------------------------------------------
    # Convert model output
    #
    # 0 = Fire
    # 1 = No Fire
    # ------------------------------------------------------

    fire_confidence = (
        1.0 - raw_output
    ) * 100.0


    no_fire_confidence = (
        raw_output
    ) * 100.0


    # ------------------------------------------------------
    # Check prediction
    # ------------------------------------------------------

    if fire_confidence >= THRESHOLD:

        false_positives.append(
            (
                filename,
                fire_confidence
            )
        )

    else:

        correct_predictions.append(
            (
                filename,
                no_fire_confidence
            )
        )


# ==========================================================
# DISPLAY RESULTS
# ==========================================================

print("\n")
print("=" * 60)
print("RESULTS")
print("=" * 60)


print(
    f"\nCorrectly classified NO FIRE:"
)

print(
    len(correct_predictions)
)


print(
    f"\nIncorrectly classified as FIRE:"
)

print(
    len(false_positives)
)


# ==========================================================
# FALSE POSITIVE RATE
# ==========================================================

total_images = len(
    correct_predictions
) + len(
    false_positives
)


if total_images > 0:

    false_positive_rate = (

        len(false_positives)
        /
        total_images

    ) * 100

else:

    false_positive_rate = 0


print(
    f"\nTraining No-Fire False Positive Rate:"
)

print(
    f"{false_positive_rate:.2f}%"
)


# ==========================================================
# SHOW FALSE POSITIVES
# ==========================================================

print("\n")
print("=" * 60)
print("NO-FIRE IMAGES PREDICTED AS FIRE")
print("=" * 60)


if len(false_positives) == 0:

    print(
        "\nExcellent! No training no-fire images "
        "were classified as fire."
    )

else:

    for filename, confidence in sorted(
        false_positives,
        key=lambda x: x[1],
        reverse=True
    ):

        print(
            f"{filename} → FIRE {confidence:.2f}%"
        )


# ==========================================================
# FINAL MESSAGE
# ==========================================================

print("\n")
print("=" * 60)
print("CHECK COMPLETED")
print("=" * 60)
