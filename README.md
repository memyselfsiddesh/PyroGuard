# 🔥 PyroGuard

## AI-Powered Real-Time Forest Fire Detection and Emergency Response System

**PyroGuard** is an AI-powered real-time forest fire detection and emergency response system developed using a **Custom Convolutional Neural Network (CNN)**.

The system analyzes live webcam frames to identify **Fire** and **No Fire** conditions. When a potential fire is detected above the defined confidence threshold, the system verifies that the detection persists for a specified duration before triggering an emergency response.

Once a fire is confirmed, PyroGuard automatically:

- 🔥 Detects the fire using a Custom CNN
- ⏱️ Verifies the detection using a fire persistence timer
- 🔔 Activates an audible fire alarm
- 📸 Captures visual evidence of the detected fire
- 🧠 Generates a Grad-CAM heatmap showing CNN attention
- 🤖 Generates AI-powered emergency evacuation guidelines
- 🖥️ Displays detection results and emergency information through a Streamlit dashboard

The project is designed as an end-to-end prototype combining **Computer Vision, Deep Learning, Explainable AI, Generative AI, and Emergency Response Automation**.

---

# 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Problem Statement](#-problem-statement)
- [Objectives](#-objectives)
- [Key Features](#-key-features)
- [System Workflow](#-system-workflow)
- [System Architecture](#-system-architecture)
- [AI Model](#-ai-model)
- [Dataset](#-dataset)
- [Model Training](#-model-training)
- [Model Evaluation](#-model-evaluation)
- [Grad-CAM Explainability](#-grad-cam-explainability)
- [Fire Verification](#-fire-verification)
- [Emergency Response](#-emergency-response)
- [AI Evacuation Guidelines](#-ai-evacuation-guidelines)
- [Web Dashboard](#-web-dashboard)
- [Project Structure](#-project-structure)
- [Technology Stack](#-technology-stack)
- [Installation](#-installation)
- [Running the Project](#-running-the-project)
- [Configuration](#-configuration)
- [Results](#-results)
- [Performance](#-performance)
- [Output Files](#-output-files)
- [Limitations](#-limitations)
- [Future Scope](#-future-scope)
- [Project Status](#-project-status)
- [Use Cases](#-use-cases)
- [Conclusion](#-conclusion)
- [Author](#-author)

---

# 🌲 Project Overview

Forest fires can spread rapidly and cause severe damage to forests, wildlife, infrastructure, and human life.

Traditional fire monitoring systems may depend on manual observation, dedicated sensors, or large-scale surveillance infrastructure.

PyroGuard approaches the problem using **computer vision and deep learning**.

A webcam provides real-time visual input. Each frame is processed by a trained Custom CNN that classifies the scene into:

- 🔥 **Fire**
- 🌲 **No Fire**

To reduce false alarms caused by temporary visual patterns, the system does not immediately trigger the emergency response from a single prediction.

Instead, a **fire verification timer** confirms that the fire condition persists for a predefined period.

After confirmation, the emergency response pipeline is activated.

---

# 🚨 Problem Statement

Develop an AI-powered system capable of detecting forest fire conditions from visual camera input and initiating an automated emergency response workflow.

The system should:

1. Analyze live camera frames.
2. Detect visible fire using deep learning.
3. Reduce false alarms through temporal verification.
4. Trigger an alarm when fire is confirmed.
5. Capture evidence of the detected event.
6. Explain the CNN prediction using Grad-CAM.
7. Generate emergency evacuation guidelines using Generative AI.
8. Present the collected information through a web dashboard.

---

# 🎯 Objectives

The major objectives of PyroGuard are:

- Develop a Custom CNN for binary fire classification.
- Detect fire from real-time webcam input.
- Distinguish fire scenes from non-fire scenes.
- Apply a configurable fire confidence threshold.
- Verify fire persistence before triggering emergency response.
- Automatically activate an audible alarm.
- Capture evidence of confirmed fire events.
- Generate explainable AI heatmaps using Grad-CAM.
- Generate AI-assisted evacuation instructions.
- Display detection and emergency information through a Streamlit dashboard.
- Provide an end-to-end prototype for AI-assisted fire monitoring.

---

# ⭐ Key Features

## 🔥 1. Real-Time Fire Detection

The system processes webcam frames using a trained Custom CNN.

Each frame is classified as:

```text
🔥 FIRE
🌲 NO FIRE
````

---

## ⏱️ 2. Fire Verification Timer

A single incorrect prediction should not immediately activate an emergency response.

PyroGuard therefore verifies that the fire condition remains present for approximately **3 seconds** before confirming the event.

The workflow is:

```text
Potential Fire
      ↓
Verification
      ↓
Fire persists
      ↓
🔥 Confirmed Fire
```

---

## 🔔 3. Fire Alarm

After fire confirmation, the system automatically activates an audible alarm using the configured WAV alarm file.

The alarm is designed to provide an immediate local warning.

---

## 📸 4. Fire Evidence Capture

When a fire event is confirmed, PyroGuard automatically captures the current webcam frame.

The image is stored in:

```text
screenshots/
```

Example:

```text
fire_20260812_153425.jpg
```

The Streamlit dashboard displays the latest captured fire evidence.

---

## 🧠 5. Grad-CAM Explainability

PyroGuard includes **Grad-CAM (Gradient-weighted Class Activation Mapping)**.

Grad-CAM provides a visual explanation of the CNN prediction by highlighting image regions that contributed strongly to the fire classification.

The generated visualization combines:

```text
Original Image
      +
CNN Attention
      ↓
Grad-CAM Heatmap
```

Heatmaps are stored in:

```text
results/fire_heatmaps/
```

Example:

```text
fire_20260812_153425_heatmap.jpg
```

The latest Grad-CAM heatmap is also displayed in the Streamlit dashboard.

> Grad-CAM provides model interpretability. It should not be interpreted as an exact pixel-level segmentation of the physical fire.

---

# ⏱️ Fire Verification

The system uses a temporal verification mechanism.

The default confirmation period is:

```text
3 seconds
```

The detection states are:

```text
SAFE
  ↓
Potential Fire
  ↓
VERIFYING
  ↓
Fire persists for required duration
  ↓
ALERT
```

The verification system helps prevent the emergency pipeline from triggering because of a single unstable prediction.

---

# 🔔 Emergency Response Workflow

After confirmed fire detection:

```text
                🔥 FIRE DETECTED
                       │
                       ▼
              ⏱️ FIRE VERIFICATION
                       │
                       ▼
              🔥 CONFIRMED FIRE
                       │
        ┌──────────────┼──────────────┐
        │              │              │
        ▼              ▼              ▼
   🔔 Alarm       📸 Screenshot    🔥 Grad-CAM
        │              │              │
        └──────────────┼──────────────┘
                       │
                       ▼
                🤖 Evacuation AI
                       │
                       ▼
              Emergency Guidelines
```

This creates an end-to-end emergency response pipeline rather than stopping at simple image classification.

---

# 🤖 AI Evacuation Guidelines

PyroGuard uses an OpenAI-compatible client connected to **OpenRouter** for generating emergency evacuation guidance.

The system sends the fire confidence information to the AI model and requests concise emergency guidance.

The generated response is organized into:

```text
1. IMMEDIATE ACTIONS

2. EVACUATION STEPS

3. SAFETY PRECAUTIONS

4. FIRST AID

5. EMERGENCY RESPONSE
```

The generated guidelines are stored locally in:

```text
latest_guidelines.txt
```

The Streamlit dashboard reads this file and presents the guidelines in an emergency guidance panel.

The system instructs the AI to:

* Prioritize human safety.
* Avoid encouraging people to approach the fire.
* Move away from smoke and flames.
* Follow emergency authorities.
* Provide practical evacuation instructions.
* Avoid inventing emergency phone numbers.

---

# 🧠 AI Model

## Custom CNN

PyroGuard Version 1 uses a **Custom Convolutional Neural Network** rather than a transfer-learning architecture.

The model performs binary image classification.

### Input

```text
224 × 224 × 3
```

Where:

* 224 = image height
* 224 = image width
* 3 = RGB channels

### Output

The model produces a single sigmoid output.

The trained class mapping is:

```text
Model Output < 0.5
        ↓
🔥 FIRE

Model Output ≥ 0.5
        ↓
🌲 NO FIRE
```

Fire confidence is calculated as:

```text
Fire Confidence = (1 - Model Output) × 100
```

No-fire confidence is calculated as:

```text
No-Fire Confidence = Model Output × 100
```

---

# 🎚️ Fire Confidence Threshold

The current fire detection threshold is:

```text
50%
```

A prediction is considered a potential fire when:

```text
Fire Confidence ≥ 50%
```

However, the emergency response is not immediately activated.

The fire must first pass the persistence verification timer.

Therefore:

```text
Fire Confidence ≥ 50%
             ↓
       VERIFYING
             ↓
   Fire persists ~3 seconds
             ↓
       🔥 CONFIRMED
```

---

# 📊 Dataset

The project uses a binary image classification dataset organized into two classes:

```text
dataset/
├── train/
│   ├── fire/
│   └── no_fire/
│
├── validation/
│   ├── fire/
│   └── no_fire/
│
└── test/
    ├── fire/
    └── no_fire/
```

### Classes

```text
1. Fire
2. No Fire
```

The No-Fire class was strengthened with additional real-world images representing situations that should not be interpreted as fire.

These included various ordinary environmental scenes and human/object images.

This was done to improve the model's ability to distinguish actual fire from visually confusing non-fire conditions.

---

# 🏋️ Model Training

The training pipeline performs image preprocessing before feeding images into the CNN.

### Preprocessing

Images are:

1. Loaded from the dataset.
2. Resized to:

```text
224 × 224
```

3. Converted to RGB.
4. Converted to floating-point values.
5. Normalized:

```text
pixel / 255.0
```

6. Passed to the CNN.

The same preprocessing pipeline is used during prediction to maintain consistency between training and inference.

---

# 📈 Model Evaluation

The trained model was evaluated using an independent test dataset.

The evaluation pipeline generates:

* Accuracy
* Loss
* Precision
* Recall
* F1-score
* Confusion Matrix
* Classification Report
* Grad-CAM visualization

Generated evaluation files are stored inside:

```text
results/
```

---

# 📊 Model Results

Current evaluation results:

| Metric            |     Result |
| ----------------- | ---------: |
| Training Accuracy | **92.20%** |
| Test Accuracy     | **88.74%** |
| Fire Precision    | **98.99%** |
| Fire Recall       | **85.96%** |
| No-Fire Recall    | **97.30%** |

### Classification Performance

```text
                 Precision    Recall    F1-Score

Fire              0.9899      0.8596     0.9202

No Fire           0.6923      0.9730     0.8090
```

Overall test accuracy:

```text
88.74%
```

---

# 📋 Confusion Matrix

The evaluated confusion matrix was:

```text
[[98 16]
 [ 1 36]]
```

Interpretation:

### Actual Fire

```text
98 → Correctly detected as Fire
16 → Fire images classified as No Fire
```

### Actual No Fire

```text
36 → Correctly classified as No Fire
1  → Incorrectly classified as Fire
```

The corresponding confusion matrix visualization is saved as:

```text
results/confusion_matrix.png
```

---

# 🔥 Grad-CAM Explainability

Grad-CAM is used after a confirmed fire event.

The system identifies a convolutional layer from the trained CNN and calculates the gradients associated with the fire prediction.

The process is:

```text
Input Fire Image
       ↓
Custom CNN
       ↓
Convolutional Feature Maps
       ↓
Gradient Calculation
       ↓
Feature Importance
       ↓
Grad-CAM Heatmap
       ↓
Overlay with Original Image
```

The output is saved as:

```text
results/fire_heatmaps/
```

The Streamlit dashboard automatically displays the latest heatmap.

### Purpose

Grad-CAM improves model interpretability by allowing the user to visually inspect which regions contributed strongly to the CNN's decision.

---

# 🖥️ Web Dashboard

PyroGuard includes a Streamlit-based dashboard.

The dashboard does not run the webcam inference itself.

Instead:

```text
OpenCV Detection Engine
          ↓
Files / Event Information
          ↓
Streamlit Dashboard
```

This design was chosen to keep webcam inference separate from the web interface and avoid excessive webcam processing and browser-side latency.

---

# 📱 Dashboard Sections

## 🎥 Live Detection

The Live Detection section displays:

* Current detection status
* Fire confidence
* Alarm status
* AI status
* Emergency response components
* AI evacuation guidelines
* Latest fire evidence
* Latest Grad-CAM heatmap

The webcam itself is handled separately through the OpenCV detection engine.

---

## 📸 Fire Evidence

The dashboard automatically searches:

```text
screenshots/
```

and displays the most recently generated fire screenshot.

---

## 🔥 Grad-CAM Heatmap

The dashboard automatically searches:

```text
results/fire_heatmaps/
```

and displays the latest heatmap.

This allows the user to visually inspect the CNN's attention during the most recent confirmed fire event.

---

## 📊 Results

The Results section displays:

### Training Performance

```text
accuracy_graph.png
loss_graph.png
```

### Model Evaluation

```text
confusion_matrix.png
classification_report.png
```

### Metrics

* Training Accuracy
* Test Accuracy
* Fire Precision
* No-Fire Recall

---

## ℹ️ About

The About section provides:

* Project description
* Objectives
* CNN architecture overview
* Model performance
* Emergency response workflow
* Future scope

---

# 🏗️ System Architecture

```text
                    ┌──────────────────┐
                    │      Webcam      │
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │ Image Preprocess │
                    │   224 × 224 RGB  │
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │    Custom CNN    │
                    └────────┬─────────┘
                             │
                    ┌────────┴────────┐
                    │                 │
                    ▼                 ▼
                 FIRE             NO FIRE
                    │
                    ▼
             Confidence ≥ 50%
                    │
                    ▼
              Fire Verification
                ~3 Seconds
                    │
                    ▼
             🔥 CONFIRMED FIRE
                    │
       ┌────────────┼────────────┐
       │            │            │
       ▼            ▼            ▼
   🔔 Alarm     📸 Evidence   🔥 Grad-CAM
       │            │            │
       └────────────┼────────────┘
                    │
                    ▼
              🤖 OpenRouter
              Evacuation AI
                    │
                    ▼
             Safety Guidelines
                    │
                    ▼
            Streamlit Dashboard
```

---

# 🔄 Complete System Workflow

```text
START
  │
  ▼
Open Webcam
  │
  ▼
Capture Frame
  │
  ▼
Preprocess Image
  │
  ▼
Custom CNN Prediction
  │
  ├─────────────── NO FIRE ───────────────┐
  │                                       │
  │                                       ▼
  │                                     SAFE
  │
  └─────────────── FIRE ──────────────────┐
                                          │
                                          ▼
                                   Check Confidence
                                          │
                                          ▼
                                   Fire ≥ 50% ?
                                          │
                              ┌───────────┴───────────┐
                              │                       │
                             NO                      YES
                              │                       │
                              ▼                       ▼
                            SAFE                 VERIFYING
                                                      │
                                                      ▼
                                              Fire persists ~3 sec?
                                                      │
                                          ┌───────────┴───────────┐
                                          │                       │
                                         NO                      YES
                                          │                       │
                                          ▼                       ▼
                                        RESET              CONFIRMED FIRE
                                                                  │
                               ┌──────────────────────────────────┼──────────────┐
                               │                                  │              │
                               ▼                                  ▼              ▼
                           🔔 Alarm                         📸 Screenshot    🔥 Grad-CAM
                               │                                  │              │
                               └──────────────────────────────────┼──────────────┘
                                                                  │
                                                                  ▼
                                                           🤖 Evacuation AI
                                                                  │
                                                                  ▼
                                                         Safety Guidelines
                                                                  │
                                                                  ▼
                                                         Streamlit Dashboard
```

---

# 🧰 Technology Stack

## Artificial Intelligence / Machine Learning

* Python
* TensorFlow
* Keras
* Custom Convolutional Neural Network
* OpenCV
* NumPy
* Grad-CAM

## Generative AI

* OpenRouter
* OpenAI-compatible Python client
* Generative AI evacuation guidance

## Dashboard

* Streamlit

## Computer Vision

* OpenCV
* Webcam processing
* Image preprocessing
* Real-time frame analysis

## Visualization

* Matplotlib
* Grad-CAM
* Confusion Matrix
* Classification Report

## Audio

* `playsound`
* WAV fire alarm

---

# 📦 Project Structure

```text
ForestFireDetection/
│
├── app.py
├── README.md
├── requirements.txt
│
├── config/
│   └── config.py
│
├── dataset/
│   ├── train/
│   │   ├── fire/
│   │   └── no_fire/
│   │
│   ├── validation/
│   │   ├── fire/
│   │   └── no_fire/
│   │
│   └── test/
│       ├── fire/
│       └── no_fire/
│
├── saved_model/
│   └── fire_detection_model.keras
│
├── screenshots/
│   └── fire_YYYYMMDD_HHMMSS.jpg
│
├── results/
│   ├── accuracy_graph.png
│   ├── loss_graph.png
│   ├── confusion_matrix.png
│   ├── classification_report.png
│   │
│   └── fire_heatmaps/
│       └── fire_YYYYMMDD_HHMMSS_heatmap.jpg
│
├── assets/
│   └── sounds/
│       └── fire_alarm.wav
│
├── latest_guidelines.txt
│
└── src/
    │
    ├── training/
    │   ├── train_model.py
    │   └── evaluate_model.py
    │
    ├── prediction/
    │   ├── predict.py
    │   └── live_detection.py
    │
    ├── utils/
    │   ├── alarm.py
    │   ├── fire_timer.py
    │   └── screenshot.py
    │
    └── genai/
        └── evacuation_ai.py
```

---

# ⚙️ Installation

## 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

Move into the project directory:

```bash
cd ForestFireDetection
```

---

# 2. Create Virtual Environment

On Windows:

```bash
python -m venv venv
```

Activate it:

```bash
venv\Scripts\activate
```

You should see:

```text
(venv)
```

at the beginning of your terminal.

---

# 3. Install Dependencies

Install the required Python packages:

```bash
python -m pip install -r requirements.txt
```

Important packages include:

```text
tensorflow
opencv-python
numpy
streamlit
playsound
openai
```

---

# 🔐 Configuration

The project uses an API key for the OpenRouter-powered evacuation AI.

Create or configure:

```text
config/config.py
```

Example:

```python
OPENROUTER_API_KEY = "YOUR_OPENROUTER_API_KEY"
```

### Security Recommendation

Do not upload your real API key to GitHub.

Use environment variables or a local configuration file excluded through `.gitignore`.

Never commit:

```text
API keys
Passwords
Private credentials
```

---

# ▶️ Running the Project

PyroGuard uses two components:

```text
1. OpenCV Detection Engine
2. Streamlit Dashboard
```

---

## Step 1 — Start the Detection Engine

From the project root:

```bash
python src/prediction/live_detection.py
```

The system will:

1. Load the trained CNN.
2. Open the webcam.
3. Start real-time prediction.
4. Display the prediction window.
5. Verify potential fire.
6. Trigger emergency response when fire is confirmed.

Press:

```text
Q
```

to stop the webcam detection engine.

---

# Step 2 — Start the Streamlit Dashboard

Open another terminal.

Activate the virtual environment:

```bash
venv\Scripts\activate
```

Run:

```bash
python -m streamlit run app.py
```

The Streamlit dashboard will open in the browser.

---

# 🔥 Running the Complete System

The recommended workflow is:

### Terminal 1

```bash
python src/prediction/live_detection.py
```

### Terminal 2

```bash
python -m streamlit run app.py
```

Then:

1. Start the webcam detection engine.
2. Allow the webcam to open.
3. Show the fire source to the camera.
4. Wait for fire verification.
5. Confirm the alarm.
6. Check the generated screenshot.
7. Check the Grad-CAM heatmap.
8. Check the generated evacuation guidelines.
9. Open the Streamlit dashboard.
10. View the latest emergency response information.

---

# 📂 Generated Output Files

During a confirmed fire event, PyroGuard generates several outputs.

## Fire Screenshot

```text
screenshots/
```

Example:

```text
fire_20260812_153425.jpg
```

---

## Grad-CAM Heatmap

```text
results/fire_heatmaps/
```

Example:

```text
fire_20260812_153425_heatmap.jpg
```

---

## AI Evacuation Guidelines

```text
latest_guidelines.txt
```

---

## Model Evaluation

```text
results/
├── accuracy_graph.png
├── loss_graph.png
├── confusion_matrix.png
└── classification_report.png
```

---

# 📊 Evaluation Artifacts

The project generates visual evaluation artifacts for model analysis.

### Accuracy Graph

```text
results/accuracy_graph.png
```

Shows training and validation accuracy.

### Loss Graph

```text
results/loss_graph.png
```

Shows training and validation loss.

### Confusion Matrix

```text
results/confusion_matrix.png
```

Shows:

* True Positives
* True Negatives
* False Positives
* False Negatives

### Classification Report

```text
results/classification_report.png
```

Contains:

* Precision
* Recall
* F1-score
* Support

---

# 🧪 Testing

The system can be tested at several levels.

## Model Testing

Test individual images using:

```bash
python src/prediction/predict.py
```

This verifies the CNN's Fire / No-Fire prediction.

---

## Live Testing

Run:

```bash
python src/prediction/live_detection.py
```

Then test:

### No Fire

Show:

* Normal room
* Human
* Objects
* Non-fire environmental scenes

Expected:

```text
SAFE
```

### Fire

Show:

* Burning flame
* Controlled visible fire source

Expected:

```text
VERIFYING
      ↓
ALERT
```

After confirmation:

```text
🔥 Fire detected
🔔 Alarm
📸 Screenshot
🔥 Grad-CAM
🤖 Evacuation AI
```

---

# 📈 Performance Summary

The current evaluated Custom CNN achieved:

```text
Training Accuracy : 92.20%

Test Accuracy     : 88.74%

Fire Precision    : 98.99%

Fire Recall       : 85.96%

No-Fire Recall    : 97.30%
```

The model demonstrates strong precision for fire detection and strong recall for the No-Fire class.

The false-positive count in the evaluated confusion matrix was:

```text
1
```

---

# ⚠️ Known Limitations

PyroGuard is a prototype and should not be treated as a certified fire safety system.

### 1. Camera Dependency

The system depends on visible fire in the camera's field of view.

It may not detect:

* Fire outside the camera view
* Fire hidden behind objects
* Very small or distant flames
* Heavy smoke without visible flames
* Poorly illuminated fire

---

### 2. Environmental Conditions

Performance can be affected by:

* Lighting
* Camera quality
* Image resolution
* Smoke
* Distance
* Weather
* Occlusion
* Motion blur

---

### 3. False Predictions

Although additional No-Fire images were included to improve robustness, a machine-learning model can still make incorrect predictions.

The system therefore uses:

```text
Confidence Threshold
        +
Temporal Verification
```

to reduce unnecessary emergency triggers.

---

### 4. Grad-CAM Limitation

Grad-CAM provides an explanation of model attention.

It does not provide an exact segmentation mask of the fire.

---

### 5. AI-Generated Safety Guidance

The evacuation guidance is generated using a Generative AI service.

It should be treated as supplementary information.

Real emergency decisions should follow instructions from:

* Fire authorities
* Police
* Disaster management authorities
* Local emergency services

---

### 6. API Dependency

The evacuation AI component requires access to the configured OpenRouter API.

If the API is unavailable, the fire detection system itself can continue operating independently.

---

### 7. Hardware Dependency

Real-time performance depends on:

* CPU/GPU capability
* Webcam resolution
* Frame processing speed
* TensorFlow performance
* System resources

The current implementation is optimized primarily for a local prototype environment.

---

# 🔮 Future Scope

PyroGuard Version 1 establishes the basic end-to-end architecture.

Future versions can introduce:

## 📡 IoT Integration

Integrate:

* Temperature sensors
* Smoke sensors
* Gas sensors
* Humidity sensors
* Environmental monitoring devices

This would combine visual and sensor-based fire detection.

---

## 🛰️ Remote Monitoring

The system could be extended to support:

* Remote camera feeds
* Multiple surveillance cameras
* Centralized monitoring
* Cloud-based dashboards

---

## 📱 Mobile Application

A mobile application could provide:

* Push notifications
* Live fire alerts
* Location information
* Emergency instructions
* Remote monitoring

---

## 🧠 Advanced AI Models

Future versions could investigate:

* MobileNet
* EfficientNet
* YOLO
* Vision Transformers
* Edge AI models

for improved speed and deployment efficiency.

---

## 🗺️ Fire Location Mapping

Future versions could integrate GPS and geographic information systems to display:

```text
Fire Location
     ↓
Map
     ↓
Nearby Safe Zones
     ↓
Evacuation Route
```

---

## 🌐 Multi-Camera Detection

A centralized system could monitor multiple cameras simultaneously.

```text
Camera 1 ─┐
Camera 2 ─┤
Camera 3 ─┼──→ Central AI Detection
Camera 4 ─┤
Camera 5 ─┘
```

---

## 📊 Historical Analytics

Future versions could maintain:

* Fire event history
* Detection timestamps
* Confidence trends
* Fire frequency
* Location statistics
* Incident reports

---

# 🏭 Potential Use Cases

PyroGuard can serve as a prototype for:

* 🌲 Forest monitoring
* 🏕️ Wildlife reserves
* 🏭 Industrial safety
* 🚧 Construction areas
* ⚡ Electrical infrastructure monitoring
* 🌾 Agricultural areas
* 🏘️ High-risk rural regions
* 🛰️ Remote surveillance systems

The architecture can be adapted to different visual fire-monitoring environments.

---

# 🔐 Safety and Responsible Use

PyroGuard is an AI-assisted detection prototype.

It should not replace certified fire detection systems, trained emergency personnel, or official emergency response infrastructure.

The system should be deployed in real-world environments only after:

* Extensive validation
* Hardware testing
* Environmental testing
* False-positive analysis
* False-negative analysis
* Safety certification where required
* Integration with authorized emergency systems

---

# 📌 Project Status

## Version 1 — Custom CNN

### ✅ Completed

* Custom CNN architecture
* Fire / No-Fire classification
* Dataset preparation
* Model training
* Model evaluation
* Confusion matrix
* Classification report
* Accuracy and loss graphs
* Real-time webcam detection
* 50% fire confidence threshold
* Fire persistence verification
* Audible alarm
* Fire evidence screenshot
* Grad-CAM heatmap
* AI-powered evacuation guidelines
* OpenRouter integration
* Streamlit dashboard
* Fire evidence visualization
* Grad-CAM visualization
* Emergency response workflow

### 🚧 Future Improvements

* IoT sensor integration
* Multi-camera monitoring
* Mobile application
* GPS-based fire location
* Cloud deployment
* Advanced edge AI
* Historical incident database
* Automated notification services
* More extensive real-world validation

---

# 🧩 End-to-End Architecture Summary

The complete PyroGuard system can be summarized as:

```text
                    PYROGUARD
                         │
                         ▼
                  📷 WEBCAM INPUT
                         │
                         ▼
                 IMAGE PREPROCESSING
                         │
                         ▼
                  🧠 CUSTOM CNN
                         │
                ┌────────┴────────┐
                │                 │
             🔥 FIRE          🌲 NO FIRE
                │                 │
                ▼                 ▼
          ≥ 50% Confidence      SAFE
                │
                ▼
         ⏱️ FIRE VERIFICATION
                │
                ▼
        🔥 CONFIRMED FIRE
                │
     ┌──────────┼───────────┬─────────────┐
     │          │           │             │
     ▼          ▼           ▼             ▼
 🔔 ALARM   📸 EVIDENCE  🔥 GRAD-CAM  🤖 GENAI
     │          │           │             │
     └──────────┴───────────┴─────────────┘
                         │
                         ▼
                🚨 SAFETY GUIDANCE
                         │
                         ▼
                🖥️ STREAMLIT
                  DASHBOARD
```

---

# 🏁 Conclusion

**PyroGuard** demonstrates how Artificial Intelligence can be integrated into an end-to-end emergency monitoring workflow.

Instead of limiting the system to:

```text
Image → Fire / No Fire
```

the project extends the pipeline to:

```text
Image
  ↓
CNN Detection
  ↓
Fire Verification
  ↓
Alarm
  ↓
Evidence Capture
  ↓
Explainable AI
  ↓
Generative AI
  ↓
Emergency Guidance
  ↓
Web Dashboard
```

The project combines **Deep Learning, Computer Vision, Explainable AI, Generative AI, and real-time automation** into a unified prototype for intelligent fire monitoring.

---

# 👨‍💻 Author

**Siddesh**

AI & Data Science Engineering Student

**Nitte Meenakshi Institute of Technology**


### Project

**PyroGuard**

**AI-Powered Real-Time Forest Fire Detection and Emergency Response System**

