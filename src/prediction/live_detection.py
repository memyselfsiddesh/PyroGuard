# ==========================================================
# PYROGUARD
# REAL-TIME FOREST FIRE DETECTION
#
# Custom CNN + Fire Verification + Alarm
# + Screenshot + Grad-CAM + Evacuation AI
# ==========================================================

import os
import sys
import cv2
import numpy as np
import tensorflow as tf
from datetime import datetime


# ==========================================================
# PROJECT ROOT
# ==========================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "../.."
    )
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# ==========================================================
# IMPORT PROJECT MODULES
# ==========================================================

from src.utils.alarm import play_alarm
from src.utils.fire_timer import confirm_fire
from src.utils.screenshot import save_screenshot
from src.genai.evacuation_ai import generate_guidelines


# ==========================================================
# CONFIGURATION
# ==========================================================

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "saved_model",
    "fire_detection_model.keras"
)

HEATMAP_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "fire_heatmaps"
)

IMAGE_SIZE = (224, 224)

FIRE_THRESHOLD = 50.0

FIRE_CONFIRMATION_TIME = 3


# ==========================================================
# CREATE HEATMAP DIRECTORY
# ==========================================================

os.makedirs(
    HEATMAP_DIR,
    exist_ok=True
)


# ==========================================================
# LOAD MODEL
# ==========================================================

print("=" * 60)
print("PYROGUARD - REAL-TIME FIRE DETECTION")
print("=" * 60)

print("\nLoading CNN model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully.")


# ==========================================================
# FIND LAST CONVOLUTIONAL LAYER
# ==========================================================

def find_gradcam_layer(model):

    preferred_layers = [
        "conv2d_2",
        "conv2d_1",
        "conv2d"
    ]

    for layer_name in preferred_layers:

        try:

            layer = model.get_layer(
                layer_name
            )

            if isinstance(
                layer,
                tf.keras.layers.Conv2D
            ):

                return layer

        except Exception:
            pass


    # ------------------------------------------------------
    # Automatic fallback
    # ------------------------------------------------------

    for layer in reversed(
        model.layers
    ):

        if isinstance(
            layer,
            tf.keras.layers.Conv2D
        ):

            return layer


    raise ValueError(
        "No Conv2D layer found."
    )


GRADCAM_LAYER = find_gradcam_layer(
    model
)

print(
    "Grad-CAM layer:",
    GRADCAM_LAYER.name
)


# ==========================================================
# BUILD GRAD-CAM MODEL
#
# IMPORTANT:
#
# We rebuild the model graph layer-by-layer.
# This avoids the Keras warning:
#
# Expected: input_layer_1
# Received: Tensor(...)
#
# and guarantees that gradients remain connected.
# ==========================================================

def build_gradcam_model():

    gradcam_input = tf.keras.Input(
        shape=(
            IMAGE_SIZE[0],
            IMAGE_SIZE[1],
            3
        ),
        name="gradcam_input"
    )

    x = gradcam_input

    conv_output = None

    for layer in model.layers:

        # --------------------------------------------------
        # Skip InputLayer
        # --------------------------------------------------

        if isinstance(
            layer,
            tf.keras.layers.InputLayer
        ):
            continue

        x = layer(x)

        # --------------------------------------------------
        # Capture target convolution output
        # --------------------------------------------------

        if layer.name == GRADCAM_LAYER.name:

            conv_output = x


    if conv_output is None:

        raise ValueError(
            "Could not connect Grad-CAM convolution layer."
        )


    return tf.keras.Model(
        inputs=gradcam_input,
        outputs=[
            conv_output,
            x
        ]
    )


print(
    "Building Grad-CAM model..."
)

grad_model = build_gradcam_model()

print(
    "Grad-CAM model ready."
)


# ==========================================================
# PREDICTION FUNCTION
# ==========================================================

def predict_fire(frame):

    # ------------------------------------------------------
    # BGR → RGB
    # ------------------------------------------------------

    image = cv2.cvtColor(
        frame,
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

    raw_prediction = model.predict(
        image,
        verbose=0
    )[0][0]


    # ======================================================
    # CLASS MAPPING
    #
    # FIRE     → output < 0.5
    # NO FIRE  → output >= 0.5
    # ======================================================

    if raw_prediction < 0.5:

        fire_confidence = (
            1.0 - raw_prediction
        ) * 100.0

        label = "FIRE"

        fire_detected = (
            fire_confidence >= FIRE_THRESHOLD
        )

        confidence = fire_confidence

    else:

        no_fire_confidence = (
            raw_prediction
        ) * 100.0

        label = "NO FIRE"

        fire_detected = False

        confidence = no_fire_confidence


    return (
        label,
        confidence,
        fire_detected
    )


# ==========================================================
# GRAD-CAM GENERATION
# ==========================================================

def generate_gradcam(
    frame,
    save_path
):

    print(
        "\nGenerating Grad-CAM heatmap..."
    )


    # ------------------------------------------------------
    # Prepare image
    # ------------------------------------------------------

    rgb_image = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    resized_image = cv2.resize(
        rgb_image,
        IMAGE_SIZE
    )

    input_image = (
        resized_image.astype(
            np.float32
        ) / 255.0
    )

    input_image = np.expand_dims(
        input_image,
        axis=0
    )


    # ------------------------------------------------------
    # Gradient calculation
    # ------------------------------------------------------

    with tf.GradientTape() as tape:

        conv_outputs, predictions = (
            grad_model(
                input_image,
                training=False
            )
        )

        # --------------------------------------------------
        # Our model's sigmoid output represents NO-FIRE.
        #
        # Therefore:
        #
        # FIRE SCORE = 1 - output
        # --------------------------------------------------

        fire_score = (
            1.0 - predictions[:, 0]
        )


    # ------------------------------------------------------
    # Get gradients
    # ------------------------------------------------------

    gradients = tape.gradient(
        fire_score,
        conv_outputs
    )


    # ------------------------------------------------------
    # Safety check
    # ------------------------------------------------------

    if gradients is None:

        print(
            "ERROR: Gradients are still None."
        )

        return None


    print(
        "Gradients calculated successfully."
    )


    # ------------------------------------------------------
    # Global average pooling
    # ------------------------------------------------------

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(1, 2)
    )


    # ------------------------------------------------------
    # Remove batch dimension
    # ------------------------------------------------------

    conv_outputs = conv_outputs[0]

    pooled_gradients = (
        pooled_gradients[0]
    )


    # ------------------------------------------------------
    # Weight feature maps
    # ------------------------------------------------------

    weighted_features = (
        conv_outputs *
        pooled_gradients
    )


    # ------------------------------------------------------
    # Create heatmap
    # ------------------------------------------------------

    heatmap = tf.reduce_sum(
        weighted_features,
        axis=-1
    )


    # ------------------------------------------------------
    # ReLU
    # ------------------------------------------------------

    heatmap = tf.maximum(
        heatmap,
        0
    )


    # ------------------------------------------------------
    # Normalize
    # ------------------------------------------------------

    max_value = tf.reduce_max(
        heatmap
    )

    max_value = float(
        max_value.numpy()
    )


    if max_value > 0:

        heatmap = (
            heatmap /
            max_value
        )


    heatmap = heatmap.numpy()


    # ------------------------------------------------------
    # Convert to 8-bit
    # ------------------------------------------------------

    heatmap = np.uint8(
        heatmap * 255
    )


    # ------------------------------------------------------
    # Resize to original frame
    # ------------------------------------------------------

    heatmap = cv2.resize(
        heatmap,
        (
            frame.shape[1],
            frame.shape[0]
        )
    )


    # ------------------------------------------------------
    # Apply color map
    # ------------------------------------------------------

    heatmap_color = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )


    # ------------------------------------------------------
    # Overlay
    # ------------------------------------------------------

    overlay = cv2.addWeighted(
        frame,
        0.60,
        heatmap_color,
        0.40,
        0
    )


    # ------------------------------------------------------
    # Add title
    # ------------------------------------------------------

    cv2.rectangle(
        overlay,
        (10, 10),
        (530, 65),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        overlay,
        "Grad-CAM: CNN Fire Attention",
        (25, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2
    )


    # ------------------------------------------------------
    # Save
    # ------------------------------------------------------

    success = cv2.imwrite(
        save_path,
        overlay
    )


    if success:

        print(
            "Grad-CAM heatmap saved successfully."
        )

        print(
            "Location:",
            save_path
        )

        return save_path

    else:

        print(
            "ERROR: Could not save Grad-CAM image."
        )

        return None


# ==========================================================
# SAVE FIRE HEATMAP
# ==========================================================

def save_fire_heatmap(frame):

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    filename = (
        f"fire_{timestamp}_heatmap.jpg"
    )

    path = os.path.join(
        HEATMAP_DIR,
        filename
    )

    return generate_gradcam(
        frame,
        path
    )


# ==========================================================
# SAVE GUIDELINES
# ==========================================================

def save_guidelines(
    guidelines
):

    path = os.path.join(
        PROJECT_ROOT,
        "latest_guidelines.txt"
    )

    try:

        with open(
            path,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(
                guidelines
            )

        print(
            "\nAI guidelines saved:"
        )

        print(
            path
        )

    except Exception as error:

        print(
            "Unable to save guidelines:",
            error
        )


# ==========================================================
# OPEN WEBCAM
# ==========================================================

print(
    "\nStarting webcam..."
)

cap = cv2.VideoCapture(
    0
)


if not cap.isOpened():

    print(
        "ERROR: Could not open webcam."
    )

    sys.exit()


print(
    "Webcam started successfully."
)

print(
    "\nPress Q to quit."
)

print("=" * 60)


# ==========================================================
# EVENT STATE
# ==========================================================

fire_event_active = False

last_heatmap_path = None


# ==========================================================
# MAIN LOOP
# ==========================================================

while True:

    ret, frame = cap.read()


    if not ret:

        print(
            "Unable to read webcam frame."
        )

        break


    try:

        # ==================================================
        # CNN PREDICTION
        # ==================================================

        label, confidence, fire_detected = (
            predict_fire(frame)
        )


        # ==================================================
        # FIRE TIMER
        # ==================================================

        confirmed_fire = confirm_fire(
            fire_detected,
            delay=FIRE_CONFIRMATION_TIME
        )


        # ==================================================
        # CONFIRMED FIRE
        # ==================================================

        if confirmed_fire:

            status = "ALERT"

            border_color = (
                0,
                0,
                255
            )

            text_color = (
                0,
                0,
                255
            )


            # ------------------------------------------------
            # Run emergency response only once
            # ------------------------------------------------

            if not fire_event_active:

                fire_event_active = True

                print(
                    "\n"
                    + "=" * 60
                )

                print(
                    "🔥 CONFIRMED FIRE DETECTED"
                )

                print(
                    f"Confidence : {confidence:.2f}%"
                )

                print(
                    "=" * 60
                )


                # ============================================
                # ALARM
                # ============================================

                print(
                    "\nActivating fire alarm..."
                )

                try:

                    play_alarm()

                    print(
                        "Fire alarm activated."
                    )

                except Exception as error:

                    print(
                        "Alarm error:",
                        error
                    )


                # ============================================
                # SCREENSHOT
                # ============================================

                print(
                    "\nSaving fire screenshot..."
                )

                try:

                    save_screenshot(
                        frame.copy()
                    )

                except Exception as error:

                    print(
                        "Screenshot error:",
                        error
                    )


                # ============================================
                # GRAD-CAM
                # ============================================

                try:

                    last_heatmap_path = (
                        save_fire_heatmap(
                            frame.copy()
                        )
                    )

                except Exception as error:

                    print(
                        "Grad-CAM error:",
                        error
                    )

                    last_heatmap_path = None


                # ============================================
                # EVACUATION AI
                # ============================================

                print(
                    "\nGenerating evacuation guidelines..."
                )

                try:

                    guidelines = (
                        generate_guidelines(
                            confidence
                        )
                    )

                    print(
                        "\n"
                        + "=" * 60
                    )

                    print(
                        "AI EVACUATION GUIDELINES"
                    )

                    print(
                        "=" * 60
                    )

                    print(
                        guidelines
                    )

                    print(
                        "=" * 60
                    )

                    save_guidelines(
                        guidelines
                    )

                except Exception as error:

                    print(
                        "Evacuation AI error:",
                        error
                    )


        # ==================================================
        # VERIFYING
        # ==================================================

        elif fire_detected:

            status = "VERIFYING"

            border_color = (
                0,
                165,
                255
            )

            text_color = (
                0,
                165,
                255
            )


        # ==================================================
        # NO FIRE
        # ==================================================

        else:

            status = "SAFE"

            border_color = (
                0,
                200,
                0
            )

            text_color = (
                0,
                200,
                0
            )

            fire_event_active = False


        # ==================================================
        # BORDER
        # ==================================================

        height, width = frame.shape[:2]

        cv2.rectangle(
            frame,
            (5, 5),
            (width - 5, height - 5),
            border_color,
            6
        )


        # ==================================================
        # INFORMATION PANEL
        # ==================================================

        cv2.rectangle(
            frame,
            (15, 15),
            (520, 165),
            (0, 0, 0),
            -1
        )


        # ==================================================
        # PREDICTION
        # ==================================================

        cv2.putText(
            frame,
            f"Prediction : {label}",
            (30, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            text_color,
            2
        )


        # ==================================================
        # CONFIDENCE
        # ==================================================

        cv2.putText(
            frame,
            f"Confidence : {confidence:.2f}%",
            (30, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            text_color,
            2
        )


        # ==================================================
        # STATUS
        # ==================================================

        cv2.putText(
            frame,
            f"Status : {status}",
            (30, 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            text_color,
            2
        )


        # ==================================================
        # HEATMAP STATUS
        # ==================================================

        if last_heatmap_path is not None:

            heatmap_status = (
                "Heatmap : SAVED"
            )

        else:

            heatmap_status = (
                "Heatmap : WAITING"
            )


        cv2.putText(
            frame,
            heatmap_status,
            (30, 155),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )


    except Exception as error:

        print(
            "Prediction error:",
            error
        )

        cv2.putText(
            frame,
            "Prediction Error",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )


    # ======================================================
    # DISPLAY WEBCAM
    # ======================================================

    cv2.imshow(
        "PyroGuard - Real-Time Fire Detection",
        frame
    )


    # ======================================================
    # QUIT
    # ======================================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):

        break


# ==========================================================
# CLEANUP
# ==========================================================

cap.release()

cv2.destroyAllWindows()

print(
    "\n"
    + "=" * 60
)

print(
    "PyroGuard detection stopped."
)

print(
    "=" * 60
)