import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import random
import time
import urllib.request
import os

# ── download hand landmark model if needed ────────────────────────────────────
MODEL_PATH = "hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("Downloading hand landmark model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
        MODEL_PATH
    )

# ── mediapipe setup ───────────────────────────────────────────────────────────
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options      = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector     = vision.HandLandmarker.create_from_options(options)

# ── game logic ────────────────────────────────────────────────────────────────
BEATS    = {"rock": "scissors", "scissors": "paper", "paper": "rock"}
LOSES_TO = {"rock": "paper", "paper": "scissors", "scissors": "rock"}

counts = {"rock": 0, "paper": 0, "scissors": 0}
score  = {"you": 0, "ai": 0, "tie": 0}

def get_ai_throw():
    total = sum(counts.values())
    if total == 0:
        return random.choice(list(counts.keys()))
    max_count = max(counts.values())
    most_frequent = [m for m, n in counts.items() if n == max_count]
    return LOSES_TO[random.choice(most_frequent)]

# ── gesture detection ─────────────────────────────────────────────────────────
def fingers_up(landmarks):
    tips   = [4, 8, 12, 16, 20]
    joints = [3, 6, 10, 14, 18]
    up = []
    up.append(landmarks[tips[0]].x < landmarks[joints[0]].x)
    for t, j in zip(tips[1:], joints[1:]):
        up.append(landmarks[t].y < landmarks[j].y)
    return up

def classify(landmarks):
    up = fingers_up(landmarks)
    extended = sum(up[1:])
    if extended == 0:
        return "rock"
    elif extended == 4:
        return "paper"
    elif up[1] and up[2] and not up[3] and not up[4]:
        return "scissors"
    return None

# ── main loop ─────────────────────────────────────────────────────────────────
COUNTDOWN = 3
HOLD_TIME = 0.6

cap          = cv2.VideoCapture(0)
state        = "waiting"
cd_start     = 0
hold_start   = 0
last_gesture = None
result_text  = ""

print("Press SPACE to start a round, Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # ── detect hands ──────────────────────────────────────────────────────
    mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    detection = detector.detect(mp_image)
    gesture   = None

    if detection.hand_landmarks:
        lm = detection.hand_landmarks[0]
        for landmark in lm:
            x = int(landmark.x * frame.shape[1])
            y = int(landmark.y * frame.shape[0])
            cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)
        gesture = classify(lm)

    now = time.time()

    # ── state machine ──────────────────────────────────────────────────────
    if state == "waiting":
        cv2.putText(frame, "SPACE = new round", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 200), 2)

    elif state == "countdown":
        remaining = COUNTDOWN - (now - cd_start)
        if remaining <= 0:
            if last_gesture:
                user = last_gesture
                ai   = get_ai_throw()
                counts[user] += 1

                if user == ai:
                    outcome = "tie"
                elif BEATS[user] == ai:
                    outcome = "you"
                else:
                    outcome = "ai"

                score[outcome] += 1
                result_text = f"You: {user}  |  AI: {ai}  →  {'You win!' if outcome == 'you' else 'AI wins!' if outcome == 'ai' else 'Tie!'}"
            else:
                result_text = "No gesture detected!"
            state = "result"
        else:
            if gesture != last_gesture:
                last_gesture = gesture
                hold_start   = now
            stable = gesture and (now - hold_start >= HOLD_TIME)

            label = f"{int(remaining) + 1}"
            color = (0, 200, 100) if stable else (0, 120, 255)
            cv2.putText(frame, label, (frame.shape[1]//2 - 30, frame.shape[0]//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 4, color, 6)
            if gesture:
                cv2.putText(frame, f"Detecting: {gesture}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    elif state == "result":
        cv2.putText(frame, result_text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 255, 100), 2)
        cv2.putText(frame, f"You {score['you']}  AI {score['ai']}  Tie {score['tie']}",
                    (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
        cv2.putText(frame, "SPACE = next round", (20, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 2)

    cv2.imshow("Rock Paper Scissors", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    if key == ord(' '):
        state        = "countdown"
        cd_start     = now
        hold_start   = now
        last_gesture = gesture

cap.release()
cv2.destroyAllWindows()