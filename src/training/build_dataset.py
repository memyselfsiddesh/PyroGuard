import tensorflow as tf

# -----------------------------
# Image Parameters
# -----------------------------
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

# -----------------------------
# Training Dataset
# -----------------------------
train_dataset = tf.keras.utils.image_dataset_from_directory(
    "dataset/train",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

# -----------------------------
# Validation Dataset
# -----------------------------
validation_dataset = tf.keras.utils.image_dataset_from_directory(
    "dataset/validation",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

# -----------------------------
# Test Dataset
# -----------------------------
test_dataset = tf.keras.utils.image_dataset_from_directory(
    "dataset/test",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

print("\nDataset Loaded Successfully!")

print("\nClass Names:")
print(train_dataset.class_names)

print("\nTraining Dataset:", train_dataset)
print("Validation Dataset:", validation_dataset)
print("Testing Dataset:", test_dataset)