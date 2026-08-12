# ==========================================================
# FOREST FIRE CNN - MODEL EVALUATION
#
# Generates:
# 1. Test accuracy
# 2. Classification report PNG
# 3. Confusion matrix PNG
# 4. Grad-CAM heatmap PNG
#
# All files are saved inside:
# results/
# ==========================================================

import os

import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)


# ==========================================================
# CONFIGURATION
# ==========================================================

MODEL_PATH = "saved_model/fire_detection_model.keras"

TEST_PATH = "dataset/test"

IMAGE_SIZE = (224, 224)

BATCH_SIZE = 32

RESULTS_DIR = "results"


# ==========================================================
# CREATE RESULTS FOLDER
# ==========================================================

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)


# ==========================================================
# CLASS NAMES
# ==========================================================

CLASS_NAMES = [
    "Fire",
    "No Fire"
]


# ==========================================================
# LOAD MODEL
# ==========================================================

print("=" * 60)
print("FOREST FIRE CNN MODEL EVALUATION")
print("=" * 60)

print("\nLoading trained model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully.")


# ==========================================================
# BUILD MODEL
# ==========================================================

# Explicitly build the loaded Sequential model.

dummy_input = tf.zeros(
    (1, 224, 224, 3),
    dtype=tf.float32
)

_ = model(dummy_input, training=False)


# ==========================================================
# LOAD TEST DATASET
# ==========================================================

print("\nLoading test dataset...")

test_dataset = tf.keras.utils.image_dataset_from_directory(

    TEST_PATH,

    image_size=IMAGE_SIZE,

    batch_size=BATCH_SIZE,

    label_mode="binary",

    shuffle=False
)


# ==========================================================
# NORMALIZATION
# ==========================================================

normalization = tf.keras.layers.Rescaling(
    1.0 / 255
)


test_dataset = test_dataset.map(
    lambda x, y: (
        normalization(x),
        y
    )
)


# ==========================================================
# MODEL EVALUATION
# ==========================================================

print("\nEvaluating model...")

test_loss, test_accuracy = model.evaluate(
    test_dataset,
    verbose=1
)


print("\n" + "=" * 50)
print("MODEL EVALUATION")
print("=" * 50)

print(
    f"Test Accuracy : {test_accuracy * 100:.2f}%"
)

print(
    f"Test Loss     : {test_loss:.4f}"
)


# ==========================================================
# COLLECT TEST IMAGES AND LABELS
# ==========================================================

true_labels = []

images_for_prediction = []


for images, labels in test_dataset:

    true_labels.extend(
        labels.numpy().flatten().astype(int)
    )

    images_for_prediction.extend(
        images.numpy()
    )


true_labels = np.array(
    true_labels
)

images_for_prediction = np.array(
    images_for_prediction
)


# ==========================================================
# MODEL PREDICTIONS
# ==========================================================

print("\nGenerating predictions...")

predictions = model.predict(
    images_for_prediction,
    verbose=1
)


# ==========================================================
# CLASSIFICATION
#
# Directory order:
#
# fire     = 0
# no_fire  = 1
#
# Sigmoid:
#
# < 0.5 = Fire
# >= 0.5 = No Fire
# ==========================================================

predicted_labels = (
    predictions.flatten() >= 0.5
).astype(int)


# ==========================================================
# CLASSIFICATION REPORT
# ==========================================================

report = classification_report(

    true_labels,

    predicted_labels,

    target_names=CLASS_NAMES,

    digits=4,

    zero_division=0
)


print("\n")
print("=" * 50)
print("CLASSIFICATION REPORT")
print("=" * 50)

print(report)


# ==========================================================
# SAVE CLASSIFICATION REPORT PNG
# ==========================================================

plt.figure(
    figsize=(10, 7)
)

plt.axis("off")


plt.text(
    0.02,
    0.95,
    "FOREST FIRE CNN\nCLASSIFICATION REPORT",
    fontsize=18,
    fontweight="bold",
    verticalalignment="top"
)


plt.text(
    0.02,
    0.80,
    f"Test Accuracy : {test_accuracy * 100:.2f}%\n"
    f"Test Loss     : {test_loss:.4f}",
    fontsize=13,
    verticalalignment="top"
)


plt.text(
    0.02,
    0.65,
    report,
    fontsize=12,
    family="monospace",
    verticalalignment="top"
)


plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "classification_report.png"
    ),
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ==========================================================
# CONFUSION MATRIX
# ==========================================================

cm = confusion_matrix(

    true_labels,

    predicted_labels
)


print("\n")
print("=" * 50)
print("CONFUSION MATRIX")
print("=" * 50)

print(cm)


# ==========================================================
# SAVE CONFUSION MATRIX PNG
# ==========================================================

plt.figure(
    figsize=(7, 6)
)

plt.imshow(
    cm
)

plt.title(
    "Forest Fire CNN - Confusion Matrix",
    fontsize=15
)

plt.colorbar()


plt.xticks(
    [0, 1],
    CLASS_NAMES
)

plt.yticks(
    [0, 1],
    CLASS_NAMES
)


plt.xlabel(
    "Predicted Label"
)

plt.ylabel(
    "True Label"
)


# ----------------------------------------------------------
# Write values
# ----------------------------------------------------------

for i in range(cm.shape[0]):

    for j in range(cm.shape[1]):

        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            fontsize=16
        )


plt.tight_layout()


plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "confusion_matrix.png"
    ),
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ==========================================================
# GRAD-CAM
# ==========================================================

print("\nGenerating Grad-CAM heatmap...")


# ==========================================================
# FIND LAST CONVOLUTIONAL LAYER
# ==========================================================

last_conv_layer = None


for layer in reversed(model.layers):

    if isinstance(
        layer,
        tf.keras.layers.Conv2D
    ):

        last_conv_layer = layer

        break


if last_conv_layer is None:

    print(
        "ERROR: No Conv2D layer found."
    )

else:

    print(
        "Grad-CAM layer:",
        last_conv_layer.name
    )


    # ======================================================
    # CREATE A FRESH FUNCTIONAL GRAPH
    # ======================================================
    #
    # Instead of relying on model.output from the loaded
    # Sequential object, create a new graph explicitly.
    #
    # ======================================================

    grad_input = tf.keras.Input(
        shape=(224, 224, 3)
    )


    # ------------------------------------------------------
    # Run the original model
    # ------------------------------------------------------

    x = grad_input


    # ------------------------------------------------------
    # Pass through every layer manually
    # ------------------------------------------------------

    conv_output = None


    for layer in model.layers:

        x = layer(x)


        if layer.name == last_conv_layer.name:

            conv_output = x


    final_output = x


    # ------------------------------------------------------
    # Functional Grad-CAM model
    # ------------------------------------------------------

    grad_model = tf.keras.Model(

        inputs=grad_input,

        outputs=[
            conv_output,
            final_output
        ]
    )


    # ======================================================
    # SELECT A REAL FIRE IMAGE
    # ======================================================
    #
    # We prefer a Fire image for Grad-CAM because we want
    # to see what the CNN focuses on when identifying fire.
    #
    # ======================================================

    fire_indices = np.where(
        true_labels == 0
    )[0]


    if len(fire_indices) > 0:

        sample_index = fire_indices[0]

    else:

        sample_index = 0


    sample_image = (
        images_for_prediction[
            sample_index
        ]
    )


    # ------------------------------------------------------
    # Add batch dimension
    # ------------------------------------------------------

    sample_input = np.expand_dims(
        sample_image,
        axis=0
    ).astype(
        np.float32
    )


    # ======================================================
    # GRADIENT CALCULATION
    # ======================================================

    with tf.GradientTape() as tape:

        conv_outputs, model_output = (
            grad_model(
                sample_input,
                training=False
            )
        )


        # --------------------------------------------------
        # Fire score
        #
        # Model output:
        #
        # 0 = Fire
        # 1 = No Fire
        #
        # Therefore:
        #
        # Fire score = 1 - output
        # --------------------------------------------------

        fire_score = (
            1.0 -
            model_output[:, 0]
        )


    # ======================================================
    # CALCULATE GRADIENTS
    # ======================================================

    gradients = tape.gradient(
        fire_score,
        conv_outputs
    )


    if gradients is None:

        print(
            "ERROR: Gradients could not be calculated."
        )

    else:

        print(
            "Gradients calculated successfully."
        )


        # ==================================================
        # GLOBAL AVERAGE POOLING
        # ==================================================

        pooled_gradients = tf.reduce_mean(

            gradients,

            axis=(0, 1, 2)
        )


        # --------------------------------------------------
        # Remove batch dimension
        # --------------------------------------------------

        conv_outputs = conv_outputs[0]


        # ==================================================
        # WEIGHT FEATURE MAPS
        # ==================================================

        heatmap = tf.reduce_sum(

            conv_outputs *
            pooled_gradients,

            axis=-1
        )


        # ==================================================
        # RELU
        # ==================================================

        heatmap = tf.maximum(
            heatmap,
            0
        )


        # ==================================================
        # NORMALIZE HEATMAP
        # ==================================================

        max_value = tf.reduce_max(
            heatmap
        )


        if float(max_value) > 0:

            heatmap = (
                heatmap /
                max_value
            )


        heatmap = heatmap.numpy()


        # ==================================================
        # ORIGINAL IMAGE
        # ==================================================

        original_image = (
            sample_image * 255
        ).astype(
            np.uint8
        )


        # ==================================================
        # RESIZE HEATMAP
        # ==================================================

        heatmap = cv2.resize(

            heatmap,

            (
                original_image.shape[1],
                original_image.shape[0]
            )
        )


        # ==================================================
        # APPLY COLOR MAP
        # ==================================================

        heatmap_uint8 = np.uint8(
            255 * heatmap
        )


        heatmap_color = cv2.applyColorMap(

            heatmap_uint8,

            cv2.COLORMAP_JET
        )


        # ==================================================
        # RGB → BGR
        # ==================================================

        original_bgr = cv2.cvtColor(

            original_image,

            cv2.COLOR_RGB2BGR
        )


        # ==================================================
        # OVERLAY
        # ==================================================

        overlay = cv2.addWeighted(

            original_bgr,

            0.6,

            heatmap_color,

            0.4,

            0
        )


        # ==================================================
        # BGR → RGB
        # ==================================================

        overlay_rgb = cv2.cvtColor(

            overlay,

            cv2.COLOR_BGR2RGB
        )


        # ==================================================
        # SAVE GRAD-CAM
        # ==================================================

        plt.figure(
            figsize=(8, 6)
        )


        plt.imshow(
            overlay_rgb
        )


        plt.title(
            "Forest Fire CNN - Grad-CAM Heatmap\n"
            "Highlighted regions influence FIRE prediction"
        )


        plt.axis("off")


        plt.savefig(

            os.path.join(
                RESULTS_DIR,
                "gradcam_heatmap.png"
            ),

            dpi=200,

            bbox_inches="tight"
        )


        plt.close()


        print(
            "Grad-CAM heatmap saved successfully."
        )


# ==========================================================
# FINAL OUTPUT
# ==========================================================

print("\n")
print("=" * 60)
print("EVALUATION COMPLETED SUCCESSFULLY")
print("=" * 60)

print(
    f"Test Accuracy : {test_accuracy * 100:.2f}%"
)

print()

print(
    "Files saved inside results/:"
)

print(
    "1. classification_report.png"
)

print(
    "2. confusion_matrix.png"
)

print(
    "3. gradcam_heatmap.png"
)

print("=" * 60)