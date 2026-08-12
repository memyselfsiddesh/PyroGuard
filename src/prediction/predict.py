# ==========================================================
# FOREST FIRE PREDICTION
#
# Loads the trained CNN model and predicts whether
# the camera frame contains FIRE or NO FIRE.
# ==========================================================

import os

import cv2
import numpy as np
import tensorflow as tf


# ==========================================================
# MODEL CONFIGURATION
# ==========================================================

MODEL_PATH = "saved_model/fire_detection_model.keras"

IMAGE_SIZE = (224, 224)


# ==========================================================
# LOAD TRAINED MODEL
# ==========================================================

model = tf.keras.models.load_model(
    MODEL_PATH
)


# ==========================================================
# FIRE CONFIDENCE THRESHOLD
# ==========================================================

# IMPORTANT:
#
# Fire is considered detected when FIRE confidence
# reaches 50% or higher.
#
# This threshold is used by the live detection system.

FIRE_THRESHOLD = 50.0


# ==========================================================
# PREDICTION FUNCTION
# ==========================================================

def predict_fire(frame):

    """
    Predict FIRE / NO FIRE from a webcam frame.

    Returns:

        label
        confidence
        fire_detected
    """


    # ------------------------------------------------------
    # Convert BGR → RGB
    # ------------------------------------------------------

    image = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # ------------------------------------------------------
    # Resize image
    # ------------------------------------------------------

    image = cv2.resize(
        image,
        IMAGE_SIZE
    )


    # ------------------------------------------------------
    # Convert to float
    # ------------------------------------------------------

    image = image.astype(
        np.float32
    )


    # ------------------------------------------------------
    # Normalize
    #
    # Same normalization used during training.
    # ------------------------------------------------------

    image = image / 255.0


    # ------------------------------------------------------
    # Add batch dimension
    #
    # Shape:
    #
    # (224,224,3)
    #
    # becomes
    #
    # (1,224,224,3)
    # ------------------------------------------------------

    image = np.expand_dims(
        image,
        axis=0
    )


    # ------------------------------------------------------
    # CNN Prediction
    # ------------------------------------------------------

    raw_prediction = model.predict(
        image,
        verbose=0
    )[0][0]


    # ======================================================
    # IMPORTANT CLASS MAPPING
    # ======================================================
    #
    # Dataset directory order:
    #
    # fire
    # no_fire
    #
    # Therefore:
    #
    # sigmoid output close to 0 → FIRE
    # sigmoid output close to 1 → NO FIRE
    #
    # ======================================================


    if raw_prediction < 0.5:

        # --------------------------------------------------
        # FIRE
        # --------------------------------------------------

        fire_confidence = (
            1.0 - raw_prediction
        ) * 100.0

        label = "FIRE"

        fire_detected = (
            fire_confidence >= FIRE_THRESHOLD
        )

        confidence = fire_confidence


    else:

        # --------------------------------------------------
        # NO FIRE
        # --------------------------------------------------

        no_fire_confidence = (
            raw_prediction
        ) * 100.0

        label = "NO FIRE"

        fire_detected = False

        confidence = no_fire_confidence


    # ------------------------------------------------------
    # Return results
    # ------------------------------------------------------

    return (
        label,
        confidence,
        fire_detected
    )