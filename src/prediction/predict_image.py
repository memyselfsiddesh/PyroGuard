import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt

# =====================================================
# Load Trained Model
# =====================================================

model = tf.keras.models.load_model(
    "saved_model/fire_detection_model.keras"
)

# =====================================================
# Image Path
# =====================================================

import os
import random

print("=" * 50)
print("FOREST FIRE IMAGE TEST")
print("=" * 50)

print("1. Fire Images")
print("2. Non Fire Images")

choice = input("\nEnter your choice (1 or 2): ")

if choice == "1":
    folder_path = "dataset/test/fire"

elif choice == "2":
    folder_path = "dataset/test/no_fire"

else:
    print("Invalid Choice")
    exit()

image_name = random.choice(os.listdir(folder_path))

image_path = os.path.join(folder_path, image_name)

print("\nSelected Image:", image_name)
# Change this path to test other images.

# =====================================================
# Load Image
# =====================================================

img = image.load_img(
    image_path,
    target_size=(224,224)
)

img_array = image.img_to_array(img)

img_array = img_array / 255.0

img_array = np.expand_dims(img_array, axis=0)

# =====================================================
# Prediction
# =====================================================

prediction = model.predict(img_array)

confidence = prediction[0][0]

# =====================================================
# Display Image
# =====================================================

plt.imshow(img)

plt.axis("off")

# =====================================================
# Output
# =====================================================

if confidence < 0.5:

    print("\n🔥 FIRE DETECTED")

    print(f"Confidence : {(1-confidence)*100:.2f}%")

else:

    print("\n🌳 NO FIRE DETECTED")

    print(f"Confidence : {confidence*100:.2f}%")

plt.show()
