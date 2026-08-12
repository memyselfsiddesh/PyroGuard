# ==========================================================
# FOREST FIRE DETECTION SYSTEM
# VERSION 1 - CUSTOM CNN
#
# Main application entry point
#
# Run:
#     python app.py
#
# ==========================================================

import os
import sys
import subprocess


# ==========================================================
# PROJECT ROOT
# ==========================================================

PROJECT_ROOT = os.path.dirname(
    os.path.abspath(__file__)
)


# ==========================================================
# LIVE DETECTION SCRIPT
# ==========================================================

LIVE_DETECTION_SCRIPT = os.path.join(
    PROJECT_ROOT,
    "src",
    "prediction",
    "live_detection.py"
)


# ==========================================================
# HEADER
# ==========================================================

print("=" * 70)
print("        FOREST FIRE DETECTION & EMERGENCY SYSTEM")
print("=" * 70)

print()
print("Version 1")
print("Custom CNN Fire Detection")
print()
print("System Components:")
print("  [1] CNN Fire Detection")
print("  [2] Live Webcam Monitoring")
print("  [3] Fire Alarm")
print("  [4] Fire Detection Timer")
print("  [5] Evidence Screenshot")
print("  [6] AI Evacuation Guidelines")
print()
print("=" * 70)


# ==========================================================
# CHECK LIVE DETECTION FILE
# ==========================================================

if not os.path.exists(LIVE_DETECTION_SCRIPT):

    print()
    print("ERROR: Live detection script not found.")
    print()
    print("Expected location:")
    print(
        LIVE_DETECTION_SCRIPT
    )

    sys.exit(1)


# ==========================================================
# START LIVE DETECTION
# ==========================================================

print()
print("Starting live fire detection...")
print()
print("Press Q inside the webcam window to stop.")
print()
print("=" * 70)


try:

    subprocess.run(

        [
            sys.executable,
            LIVE_DETECTION_SCRIPT
        ],

        cwd=PROJECT_ROOT,

        check=True

    )


except KeyboardInterrupt:

    print()
    print("System stopped by user.")


except subprocess.CalledProcessError as error:

    print()
    print("=" * 70)
    print("LIVE DETECTION ENCOUNTERED AN ERROR")
    print("=" * 70)

    print(
        f"\nExit code: {error.returncode}"
    )


finally:

    print()
    print("=" * 70)
    print("FOREST FIRE DETECTION SYSTEM STOPPED")
    print("=" * 70)