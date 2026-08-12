import time

# Fire detection timer
fire_start_time = None


def confirm_fire(fire_detected, delay=3):

    global fire_start_time

    # Fire detected
    if fire_detected:

        # First frame
        if fire_start_time is None:
            fire_start_time = time.time()

        # Fire present for required seconds
        elif time.time() - fire_start_time >= delay:
            return True

    else:
        fire_start_time = None

    return False