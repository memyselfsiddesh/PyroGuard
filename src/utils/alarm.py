# ==========================================================
# PYROGUARD FIRE ALARM
# ==========================================================
#
# Plays the fire alarm when a confirmed fire event occurs.
#
# ==========================================================

import os
import threading

from playsound import playsound


# ==========================================================
# PROJECT ROOT
# ==========================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "../.."
    )
)


# ==========================================================
# ALARM FILE
# ==========================================================

ALARM_PATH = os.path.join(
    PROJECT_ROOT,
    "assets",
    "sounds",
    "fire_alarm.wav"
)


# ==========================================================
# ALARM STATE
# ==========================================================

alarm_running = False

alarm_lock = threading.Lock()


# ==========================================================
# PLAY ALARM
# ==========================================================

def play_alarm():

    global alarm_running

    with alarm_lock:

        if alarm_running:
            return

        alarm_running = True


    def sound():

        global alarm_running

        try:

            if not os.path.exists(ALARM_PATH):

                print(
                    f"Alarm file not found: {ALARM_PATH}"
                )

                return

            playsound(
                ALARM_PATH
            )

        except Exception as error:

            print(
                "Alarm Error:",
                error
            )

        finally:

            with alarm_lock:

                alarm_running = False


    threading.Thread(
        target=sound,
        daemon=True
    ).start()


# ==========================================================
# RESET ALARM
# ==========================================================

def reset_alarm():

    global alarm_running

    with alarm_lock:

        alarm_running = False