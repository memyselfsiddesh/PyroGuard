# ==========================================================
# CNN MODEL MAPPING DIAGNOSTIC
#
# This checks:
# 1. Actual class order
# 2. Training accuracy
# 3. Raw model outputs for each class
# 4. Whether our Fire / No Fire interpretation is correct
# ==========================================================

import os

import numpy as np
import tensorflow as tf


# ==========================================================
# CONFIGURATION
# ==========================================================

MODEL_PATH = "saved_model/fire_detection_model.keras"

TRAIN_PATH = "dataset/train"

IMAGE_SIZE = (224, 224)

BATCH_SIZE = 32


# ==========================================================
# HEADER
# ==========================================================

print("=" * 70)
print("FOREST FIRE CNN - MODEL MAPPING DIAGNOSTIC")
print("=" * 70)


# ==========================================================
# LOAD DATASET
# ==========================================================

print("\nLoading training dataset...")

train_dataset = tf.keras.utils.image_dataset_from_directory(

    TRAIN_PATH,

    image_size=IMAGE_SIZE,

    batch_size=BATCH_SIZE,

    label_mode="binary",

    shuffle=False
)


print("\nKeras class names:")

print(
    train_dataset.class_names
)


# ==========================================================
# NORMALIZATION
# ==========================================================

normalization = tf.keras.layers.Rescaling(
    1.0 / 255
)


train_dataset = train_dataset.map(

    lambda x, y: (
        normalization(x),
        y
    )
)


# ==========================================================
# LOAD MODEL
# ==========================================================

print("\nLoading trained model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully.")


# ==========================================================
# MODEL SUMMARY
# ==========================================================

print("\nModel output shape:")

print(
    model.output_shape
)


# ==========================================================
# EVALUATE MODEL DIRECTLY
# ==========================================================

print("\nEvaluating model on TRAINING dataset...")

train_loss, train_accuracy = model.evaluate(

    train_dataset,

    verbose=1
)


print("\n" + "=" * 70)

print(
    f"Training Accuracy : {train_accuracy * 100:.2f}%"
)

print(
    f"Training Loss     : {train_loss:.4f}"
)


# ==========================================================
# GET RAW PREDICTIONS
# ==========================================================

print("\nGenerating raw predictions...")

raw_predictions = model.predict(

    train_dataset,

    verbose=1
).flatten()


# ==========================================================
# GET TRUE LABELS
# ==========================================================

true_labels = np.concatenate([

    labels.numpy().flatten()

    for _, labels in train_dataset

])


true_labels = true_labels.astype(int)


# ==========================================================
# SEPARATE OUTPUTS BY CLASS
# ==========================================================

fire_outputs = raw_predictions[
    true_labels == 0
]


no_fire_outputs = raw_predictions[
    true_labels == 1
]


# ==========================================================
# FIRE CLASS ANALYSIS
# ==========================================================

print("\n")
print("=" * 70)
print("FIRE CLASS ANALYSIS")
print("=" * 70)

print(
    f"Number of Fire images     : {len(fire_outputs)}"
)

print(
    f"Average raw output        : {np.mean(fire_outputs):.4f}"
)

print(
    f"Minimum raw output        : {np.min(fire_outputs):.4f}"
)

print(
    f"Maximum raw output        : {np.max(fire_outputs):.4f}"
)


# ==========================================================
# NO FIRE CLASS ANALYSIS
# ==========================================================

print("\n")
print("=" * 70)
print("NO FIRE CLASS ANALYSIS")
print("=" * 70)

print(
    f"Number of No-Fire images  : {len(no_fire_outputs)}"
)

print(
    f"Average raw output        : {np.mean(no_fire_outputs):.4f}"
)

print(
    f"Minimum raw output        : {np.min(no_fire_outputs):.4f}"
)

print(
    f"Maximum raw output        : {np.max(no_fire_outputs):.4f}"
)


# ==========================================================
# STANDARD KERAS PREDICTION
#
# >= 0.5 = class 1
# < 0.5  = class 0
# ==========================================================

predicted_labels = (
    raw_predictions >= 0.5
).astype(int)


# ==========================================================
# CLASS-WISE ACCURACY
# ==========================================================

fire_correct = np.sum(

    predicted_labels[
        true_labels == 0
    ] == 0

)


no_fire_correct = np.sum(

    predicted_labels[
        true_labels == 1
    ] == 1

)


print("\n")
print("=" * 70)
print("CLASS-WISE TRAINING ACCURACY")
print("=" * 70)

print(
    f"Fire correct    : "
    f"{fire_correct}/{len(fire_outputs)}"
)

print(
    f"No Fire correct : "
    f"{no_fire_correct}/{len(no_fire_outputs)}"
)


fire_accuracy = (

    fire_correct /
    len(fire_outputs)
) * 100


no_fire_accuracy = (

    no_fire_correct /
    len(no_fire_outputs)
) * 100


print(
    f"\nFire accuracy    : {fire_accuracy:.2f}%"
)

print(
    f"No Fire accuracy : {no_fire_accuracy:.2f}%"
)


# ==========================================================
# FINAL INTERPRETATION
# ==========================================================

print("\n")
print("=" * 70)
print("INTERPRETATION")
print("=" * 70)


if (

    np.mean(fire_outputs) < 0.5

    and

    np.mean(no_fire_outputs) >= 0.5

):

    print(
        "\n✓ Mapping appears CORRECT."
    )

    print(
        "  Fire  → output below 0.5"
    )

    print(
        "  NoFire → output above 0.5"
    )


elif (

    np.mean(fire_outputs) >= 0.5

    and

    np.mean(no_fire_outputs) < 0.5

):

    print(
        "\n⚠ MODEL OUTPUT MAPPING APPEARS REVERSED."
    )

    print(
        "  Fire images produce output above 0.5"
    )

    print(
        "  No-Fire images produce output below 0.5"
    )


else:

    print(
        "\n⚠ Classes are not cleanly separated."
    )

    print(
        "The model is producing overlapping outputs."
    )


print("\n")
print("=" * 70)
print("DIAGNOSTIC COMPLETED")
print("=" * 70)