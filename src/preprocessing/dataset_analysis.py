import os
from PIL import Image
import matplotlib.pyplot as plt

# Dataset paths
fire_path = "dataset/fire_dataset/fire_images"
non_fire_path = "dataset/fire_dataset/non_fire_images"

# Count images
fire_images = os.listdir(fire_path)
non_fire_images = os.listdir(non_fire_path)

print("=" * 50)
print("FOREST FIRE DATASET ANALYSIS")
print("=" * 50)

print(f"🔥 Fire Images      : {len(fire_images)}")
print(f"🌳 Non-Fire Images : {len(non_fire_images)}")
print(f"📸 Total Images    : {len(fire_images) + len(non_fire_images)}")

print("=" * 50)

# Display one sample image from each class
fire_sample = Image.open(os.path.join(fire_path, fire_images[0]))
non_fire_sample = Image.open(os.path.join(non_fire_path, non_fire_images[0]))

plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(fire_sample)
plt.title("Fire")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(non_fire_sample)
plt.title("Non Fire")
plt.axis("off")

plt.show()

# Print image sizes
print("Fire Image Size:", fire_sample.size)
print("Non Fire Image Size:", non_fire_sample.size)