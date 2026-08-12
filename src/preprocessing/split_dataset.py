import os
import shutil
import random
from sklearn.model_selection import train_test_split

# -----------------------------
# Dataset Paths
# -----------------------------
fire_path = "dataset/fire_dataset/fire_images"
non_fire_path = "dataset/fire_dataset/non_fire_images"

# -----------------------------
# Output folders
# -----------------------------
folders = [
    "dataset/train/fire",
    "dataset/train/no_fire",
    "dataset/validation/fire",
    "dataset/validation/no_fire",
    "dataset/test/fire",
    "dataset/test/no_fire"
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)

# -----------------------------
# Function to split dataset
# -----------------------------
def split_images(source_folder, train_folder, val_folder, test_folder):

    images = os.listdir(source_folder)

    random.shuffle(images)

    train_images, temp_images = train_test_split(
        images,
        test_size=0.30,
        random_state=42
    )

    val_images, test_images = train_test_split(
        temp_images,
        test_size=0.50,
        random_state=42
    )

    for img in train_images:
        shutil.copy(
            os.path.join(source_folder, img),
            os.path.join(train_folder, img)
        )

    for img in val_images:
        shutil.copy(
            os.path.join(source_folder, img),
            os.path.join(val_folder, img)
        )

    for img in test_images:
        shutil.copy(
            os.path.join(source_folder, img),
            os.path.join(test_folder, img)
        )

    return len(train_images), len(val_images), len(test_images)

# -----------------------------
# Split Fire Images
# -----------------------------
fire_train, fire_val, fire_test = split_images(
    fire_path,
    "dataset/train/fire",
    "dataset/validation/fire",
    "dataset/test/fire"
)

# -----------------------------
# Split Non Fire Images
# -----------------------------
non_train, non_val, non_test = split_images(
    non_fire_path,
    "dataset/train/no_fire",
    "dataset/validation/no_fire",
    "dataset/test/no_fire"
)

# -----------------------------
# Print Summary
# -----------------------------
print("=" * 50)
print("DATASET SPLITTING COMPLETED")
print("=" * 50)

print("\n🔥 FIRE IMAGES")
print(f"Train      : {fire_train}")
print(f"Validation : {fire_val}")
print(f"Test        : {fire_test}")

print("\n🌳 NON FIRE IMAGES")
print(f"Train      : {non_train}")
print(f"Validation : {non_val}")
print(f"Test        : {non_test}")

print("\nDataset is ready for CNN Training.")