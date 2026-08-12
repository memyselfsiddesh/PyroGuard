import os

folders = [
    "models",
    "saved_model",
    "outputs",
    "frontend",
    "docs",
    "logs",
    "results",

    "src",
    "src/preprocessing",
    "src/training",
    "src/prediction",
    "src/utils",

    "assets",
    "assets/icons",
    "assets/sounds"
]

files = [
    "app.py",
    "train.py",
    "predict.py",
    "README.md",
    ".gitignore",

    "frontend/interface.py",

    "src/preprocessing/preprocess.py",
    "src/training/model.py",
    "src/training/train_model.py",
    "src/prediction/live_detection.py",
    "src/utils/helper.py"
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)

for file in files:
    if not os.path.exists(file):
        open(file, "w").close()

print("✅ Project structure created successfully!")