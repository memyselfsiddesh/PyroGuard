import os
from PIL import Image

# Dataset folders
fire_path = "dataset/fire_dataset/fire_images"
non_fire_path = "dataset/fire_dataset/non_fire_images"


def check_images(folder_path, class_name):
    print(f"\nChecking {class_name} images...")

    total = 0
    valid = 0
    corrupted = []

    for image_name in os.listdir(folder_path):
        image_path = os.path.join(folder_path, image_name)

        total += 1

        try:
            with Image.open(image_path) as img:
                img.verify()
            valid += 1

        except Exception:
            corrupted.append(image_name)

    print(f"Total Images      : {total}")
    print(f"Valid Images      : {valid}")
    print(f"Corrupted Images  : {len(corrupted)}")

    if corrupted:
        print("\nCorrupted Files:")
        for file in corrupted:
            print(file)

    return corrupted


fire_corrupted = check_images(fire_path, "Fire")
non_fire_corrupted = check_images(non_fire_path, "Non Fire")

print("\n" + "=" * 50)
print("DATASET CHECK COMPLETED")
print("=" * 50)

if len(fire_corrupted) == 0 and len(non_fire_corrupted) == 0:
    print("✅ No corrupted images found.")
else:
    print("⚠ Corrupted images detected.")