import tensorflow as tf

from model import create_model

# -----------------------------------------
# Configuration
# -----------------------------------------

IMAGE_SIZE = (224,224)

BATCH_SIZE = 32

EPOCHS = 20

# -----------------------------------------
# Load Dataset
# -----------------------------------------

train_dataset = tf.keras.utils.image_dataset_from_directory(
    "dataset/train",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=True,
    seed=42
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    "dataset/validation",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

# -----------------------------------------
# Normalize Images
# -----------------------------------------

normalization = tf.keras.layers.Rescaling(1./255)
data_augmentation = tf.keras.Sequential([

    tf.keras.layers.RandomFlip("horizontal"),

    tf.keras.layers.RandomRotation(0.15),

    tf.keras.layers.RandomZoom(0.15),

    tf.keras.layers.RandomContrast(0.20)

])

train_dataset = train_dataset.map(

    lambda x,y:(
        data_augmentation(
            normalization(x),
            training=True
        ),
        y
    )

)

validation_dataset = validation_dataset.map(

    lambda x,y:(
        normalization(x),
        y
    )

)
# -----------------------------------------
# Build Model
# -----------------------------------------

model = create_model()

# -----------------------------------------
# Compile
# -----------------------------------------

model.compile(

    optimizer="adam",

    loss="binary_crossentropy",

    metrics=["accuracy"]

)

# -----------------------------------------
# Callbacks
# -----------------------------------------

early_stop = tf.keras.callbacks.EarlyStopping(

    monitor="val_loss",

    patience=5,

    restore_best_weights=True

)

checkpoint = tf.keras.callbacks.ModelCheckpoint(

    "saved_model/fire_detection_model.keras",

    save_best_only=True

)

# -----------------------------------------
# Train Model
# -----------------------------------------

history = model.fit(

    train_dataset,

    validation_data=validation_dataset,

    epochs=EPOCHS,

    callbacks=[early_stop, checkpoint]

)

print("\nTraining Completed Successfully!")

import matplotlib.pyplot as plt
import os

# ==========================================================
# Create Results Folder
# ==========================================================
os.makedirs("results", exist_ok=True)

# ==========================================================
# Accuracy Graph
# ==========================================================

plt.figure(figsize=(8,6))

plt.plot(history.history["accuracy"], marker="o", linewidth=2,
         label="Training Accuracy")

plt.plot(history.history["val_accuracy"], marker="o", linewidth=2,
         label="Validation Accuracy")

plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.grid(True)
plt.legend()

plt.tight_layout()

plt.savefig("results/accuracy_graph.png")

plt.close()


# ==========================================================
# Loss Graph
# ==========================================================

plt.figure(figsize=(8,6))

plt.plot(history.history["loss"], marker="o", linewidth=2,
         label="Training Loss")

plt.plot(history.history["val_loss"], marker="o", linewidth=2,
         label="Validation Loss")

plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.legend()

plt.tight_layout()

plt.savefig("results/loss_graph.png")

plt.close()

print("=" * 60)
print("Graphs Saved Successfully!")
print("Location : results/")
print("=" * 60)