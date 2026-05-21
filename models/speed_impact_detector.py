from collections import deque

SPEED_DROP_THRESHOLD = 25   # km/h
WINDOW = 3

speed_history = {}

def detect_speed_impact(vid, speed):
    if vid not in speed_history:
        speed_history[vid] = deque(maxlen=WINDOW)

    speed_history[vid].append(speed)

    if len(speed_history[vid]) < WINDOW:
        return False

    max_speed = max(speed_history[vid])
    drop = max_speed - speed

    # IMPACT only if sharp drop AND vehicle almost stopped
    if drop >= SPEED_DROP_THRESHOLD and speed < 5:
        return True

    return False
