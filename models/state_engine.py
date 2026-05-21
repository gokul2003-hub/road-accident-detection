# =====================================
# state_engine.py
# Accident state engine with bounded post-accident recovery
# =====================================

from collections import deque

SAFE = "SAFE"
IMMINENT = "IMMINENT"
ACCIDENT = "ACCIDENT"
POST = "POST"

STATE_INDEX = {SAFE: 0, IMMINENT: 1, ACCIDENT: 2, POST: 3}

SAFE_RISK_MAX = 18
IMMINENT_RISK_MIN = 55
IMMINENT_NEARMISS_MIN = 40

CONFIRM_FRAMES = {
    SAFE: 3,
    IMMINENT: 3,
    ACCIDENT: 1,
    POST: 5,
}
POST_RELEASE_FRAMES = 15


class AccidentStateEngine:
    def __init__(self):
        self.current_state = SAFE
        self.frame_counter = 0
        self.lock_accident = False
        self.risk_history = deque(maxlen=12)
        self.near_miss_history = deque(maxlen=12)
        self.state_history = deque(maxlen=20)

    def _smooth(self, history, value):
        history.append(float(value))
        return sum(history) / len(history)

    def update(self, risk_percent, near_miss_percent, accident_detected):
        if accident_detected:
            self.current_state = ACCIDENT
            self.lock_accident = True
            self.frame_counter = 0
            self.state_history.append(self.current_state)
            return self.current_state

        if self.lock_accident:
            self.frame_counter += 1
            if self.frame_counter >= CONFIRM_FRAMES[POST]:
                self.current_state = POST
            if self.frame_counter >= POST_RELEASE_FRAMES:
                self.current_state = SAFE
                self.lock_accident = False
                self.frame_counter = 0
            self.state_history.append(self.current_state)
            return self.current_state

        risk = self._smooth(self.risk_history, risk_percent)
        near_miss = self._smooth(self.near_miss_history, near_miss_percent)

        next_state = self.current_state
        if self.current_state == SAFE:
            if risk >= IMMINENT_RISK_MIN and near_miss >= IMMINENT_NEARMISS_MIN:
                self.frame_counter += 1
                if self.frame_counter >= CONFIRM_FRAMES[IMMINENT]:
                    next_state = IMMINENT
                    self.frame_counter = 0
            else:
                self.frame_counter = 0
        elif self.current_state == IMMINENT:
            if risk < SAFE_RISK_MAX:
                next_state = SAFE
                self.frame_counter = 0

        if STATE_INDEX[next_state] < STATE_INDEX[self.current_state]:
            next_state = self.current_state

        self.current_state = next_state
        self.state_history.append(self.current_state)
        return self.current_state
