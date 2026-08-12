import cv2
import os
from datetime import datetime

# Prevent multiple screenshots
last_saved_time = None


def save_screenshot(frame):

    global last_saved_time

    os.makedirs("screenshots", exist_ok=True)

    current_time = datetime.now()

    # Save only one screenshot every 10 seconds
    if last_saved_time is not None:

        difference = (current_time - last_saved_time).total_seconds()

        if difference < 10:
            return

    filename = current_time.strftime("fire_%Y%m%d_%H%M%S.jpg")

    path = os.path.join("screenshots", filename)

    cv2.imwrite(path, frame)

    last_saved_time = current_time

    print(f"\nScreenshot Saved : {path}")