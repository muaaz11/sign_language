# import cv2
# import numpy as np
# import mediapipe as mp
# import torch
# import torch.nn as nn
# from collections import deque

# # ─────────────────────────────────────────────
# # CONFIG
# # ─────────────────────────────────────────────
# SENTENCES = [
#    "idle",
#     "My",
#     "name",
#     "is",
#     "you",
#     "how are",
#     "hello",
#     "I",
#     "love",
#     "need",
#     "water",
#     "what",
# ]

# SEQUENCE_LENGTH      = 30
# FEATURE_SIZE         = 258
# CONFIDENCE_THRESHOLD = 0.70
# LOW_CONF_THRESHOLD   = 0.40
# MODEL_PATH           = "bilstm.pth"
# HIDDEN_SIZE          = 64
# NUM_LAYERS           = 2
# DROPOUT              = 0.4
# MOTION_GATE          = 0.01
# PRED_HISTORY_LEN     = 3
# LOCK_DISPLAY_FRAMES  = 45   # how long a locked word stays highlighted before resetting to listen for next sign

# # ─────────────────────────────────────────────
# # MODEL
# # ─────────────────────────────────────────────
# class ASLLSTMModel(nn.Module):
#     def __init__(self, input_size, hidden_size, num_layers, num_classes, dropout):
#         super().__init__()
#         self.lstm = nn.LSTM(
#             input_size=input_size,
#             hidden_size=hidden_size,
#             num_layers=num_layers,
#             batch_first=True,
#             dropout=dropout if num_layers > 1 else 0.0,
#             bidirectional=True
#         )
#         self.dropout = nn.Dropout(dropout)
#         self.fc1     = nn.Linear(hidden_size * 2, 64)
#         self.relu    = nn.ReLU()
#         self.fc2     = nn.Linear(64, num_classes)

#     def forward(self, x):
#         out, _ = self.lstm(x)
#         out = out[:, -1, :]
#         out = self.dropout(out)
#         out = self.relu(self.fc1(out))
#         return self.fc2(out)

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model  = ASLLSTMModel(FEATURE_SIZE, HIDDEN_SIZE, NUM_LAYERS, len(SENTENCES), DROPOUT).to(device)
# model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
# model.eval()
# print(f"[INFO] Model loaded from {MODEL_PATH}")

# # ─────────────────────────────────────────────
# # MEDIAPIPE
# # ─────────────────────────────────────────────
# mp_holistic = mp.solutions.holistic
# mp_drawing  = mp.solutions.drawing_utils

# def mediapipe_detection(frame, model_mp):
#     rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#     rgb.flags.writeable = False
#     results = model_mp.process(rgb)
#     rgb.flags.writeable = True
#     return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), results

# def draw_landmarks(frame, results):
#     if results.pose_landmarks:
#         mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
#     if results.left_hand_landmarks:
#         mp_drawing.draw_landmarks(frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
#     if results.right_hand_landmarks:
#         mp_drawing.draw_landmarks(frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

# def extract_keypoints(results):
#     LEFT_SHOULDER  = 11
#     RIGHT_SHOULDER = 12

#     pose = np.array([[lm.x, lm.y, lm.z, lm.visibility]
#                      for lm in results.pose_landmarks.landmark]) \
#            if results.pose_landmarks else np.zeros((33, 4))

#     if results.pose_landmarks:
#         left_sh  = pose[LEFT_SHOULDER, :3]
#         right_sh = pose[RIGHT_SHOULDER, :3]
#         center   = (left_sh + right_sh) / 2.0
#         shoulder_dist = np.linalg.norm(left_sh - right_sh)
#         if shoulder_dist < 1e-6:
#             shoulder_dist = 1.0
#     else:
#         center = np.zeros(3)
#         shoulder_dist = 1.0

#     pose_norm = np.concatenate(
#         [(pose[:, :3] - center) / shoulder_dist, pose[:, 3:4]], axis=1
#     )

#     if results.left_hand_landmarks:
#         lh = np.array([[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks.landmark])
#         lh = ((lh - center) / shoulder_dist).flatten()
#     else:
#         lh = np.zeros(63)

#     if results.right_hand_landmarks:
#         rh = np.array([[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks.landmark])
#         rh = ((rh - center) / shoulder_dist).flatten()
#     else:
#         rh = np.zeros(63)

#     return np.concatenate([pose_norm.flatten(), lh, rh])  # 258 total

# # ─────────────────────────────────────────────
# # STATE
# # ─────────────────────────────────────────────
# sequence         = deque(maxlen=SEQUENCE_LENGTH)
# prediction_probs = deque(maxlen=PRED_HISTORY_LEN)
# current_pred     = "..."
# confidence       = 0.0
# sentence_words   = []     # <-- the actual sentence being built
# prev_keypoints   = None
# locked           = False
# locked_timer     = 0
# buffer_fill      = 0.0
# status           = "idle"
# status_timer     = 0

# # ─────────────────────────────────────────────
# # MAIN LOOP
# # ─────────────────────────────────────────────
# cap = cv2.VideoCapture(0)

# with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret:
#             break

#         frame, results = mediapipe_detection(frame, holistic)
#         draw_landmarks(frame, results)

#         kp = extract_keypoints(results)

#         motion = np.mean(np.abs(kp - prev_keypoints)) if prev_keypoints is not None else 0
#         prev_keypoints = kp.copy()

#         # ── Prediction logic ──
#         if not locked:
#             sequence.append(kp)
#             buffer_fill = len(sequence) / SEQUENCE_LENGTH

#             if len(sequence) == SEQUENCE_LENGTH and motion > MOTION_GATE:
#                 input_tensor = torch.tensor(
#                     np.array(sequence), dtype=torch.float32
#                 ).unsqueeze(0).to(device)

#                 with torch.no_grad():
#                     probs      = torch.softmax(model(input_tensor), dim=1)[0].cpu().numpy()
#                     pred_idx   = int(np.argmax(probs))
#                     confidence = float(probs[pred_idx])

#                 prediction_probs.append(probs)

#                 if len(prediction_probs) == prediction_probs.maxlen:
#                     avg_probs  = np.mean(np.array(prediction_probs), axis=0)
#                     avg_idx    = int(np.argmax(avg_probs))
#                     avg_conf   = float(avg_probs[avg_idx])
#                     preds_list = [int(np.argmax(p)) for p in prediction_probs]

#                     top3 = np.argsort(avg_probs)[::-1][:3]
#                     print("\n--------------------")
#                     for idx in top3:
#                          print(f"{SENTENCES[idx]} : {avg_probs[idx]:.3f}")
#                          print("--------------------")

#                     if (avg_conf >= CONFIDENCE_THRESHOLD) or (len(set(preds_list)) == 1):
#                         current_pred = SENTENCES[avg_idx]
#                         locked       = True
#                         locked_timer = 0
#                         prediction_probs.clear()
#                         status = "locked"

#     # Sirf high confidence pe add karo, consensus pe nahi
#                         if current_pred != "idle" and avg_conf >= CONFIDENCE_THRESHOLD:
#                             if not sentence_words or sentence_words[-1] != current_pred:
#                                 sentence_words.append(current_pred)

#                     else:
#                         status = "buffering"
#                         if confidence >= LOW_CONF_THRESHOLD:
#                             current_pred = f"{SENTENCES[pred_idx]}? ({confidence*100:.0f}%)"
#                         else:
#                             current_pred = "..."
#             else:
#                 status = "buffering"

#         else:
#             locked_timer += 1
#             buffer_fill = 1.0
#             if locked_timer >= LOCK_DISPLAY_FRAMES:
#                 locked       = False
#                 locked_timer = 0
#                 prediction_probs.clear()
#                 sequence.clear()
#                 status = "idle"

#         if status_timer > 0:
#             status_timer -= 1
#             if status_timer == 0 and not locked:
#                 current_pred = "..."
#                 confidence   = 0.0
#                 status       = "idle"

#         # ─────────────────────────────────────
#         # UI
#         # ─────────────────────────────────────
#         h, w = frame.shape[:2]

#         # Top bar
#         cv2.rectangle(frame, (0, 0), (w, 60), (50, 50, 50), -1)
#         cv2.putText(frame, "ASL Sentence Builder", (10, 40),
#                     cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
#         if locked:
#             cv2.putText(frame, "LOCKED", (w - 120, 40),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

#         # Buffer progress bar
#         if not locked:
#             bar_x, bar_y, bar_w, bar_h = 10, 70, 300, 18
#             cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (90, 90, 90), -1)
#             fill_w    = int(bar_w * buffer_fill)
#             bar_color = (0, 200, 255) if status == "buffering" else (120, 120, 120)
#             cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_color, -1)
#             cv2.putText(frame, f"Capturing: {int(buffer_fill*100)}%", (bar_x, bar_y - 6),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

#         # Status label
#         status_text = {
#             "idle":           "Waiting for next sign...",
#             "buffering":      "Reading your sign...",
#             "low_confidence": "Not confident - please repeat",
#             "locked":         "Word added!"
#         }.get(status, "")
#         status_color = {
#             "idle":           (180, 180, 180),
#             "buffering":      (0, 200, 255),
#             "low_confidence": (0, 140, 255),
#             "locked":         (0, 255, 0)
#         }.get(status, (200, 200, 200))
#         cv2.putText(frame, status_text, (10, 110),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)

#         # ── SENTENCE BAR (the main output) ──
#         sentence_text = " ".join(sentence_words) if sentence_words else "..."
#         cv2.rectangle(frame, (0, h - 130), (w, h - 100), (20, 20, 20), -1)
#         cv2.putText(frame, "Sentence:", (10, h - 108),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 150), 1)

#         # Bottom prediction panel
#         cv2.rectangle(frame, (0, h - 100), (w, h), (0, 0, 0), -1)
#         cv2.putText(frame, sentence_text, (10, h - 65),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 120), 2)

#         # Live single-word prediction + confidence bar (smaller, secondary info)
#         conf_bar_x, conf_bar_y, conf_bar_w, conf_bar_h = 10, h - 35, 250, 14
#         cv2.rectangle(frame, (conf_bar_x, conf_bar_y),
#                       (conf_bar_x + conf_bar_w, conf_bar_y + conf_bar_h), (90, 90, 90), -1)
#         conf_fill = int(conf_bar_w * min(confidence, 1.0))
#         if confidence >= CONFIDENCE_THRESHOLD:
#             conf_color = (0, 255, 0)
#         elif confidence >= LOW_CONF_THRESHOLD:
#             conf_color = (0, 165, 255)
#         else:
#             conf_color = (0, 0, 255)
#         cv2.rectangle(frame, (conf_bar_x, conf_bar_y),
#                       (conf_bar_x + conf_fill, conf_bar_y + conf_bar_h), conf_color, -1)
#         cv2.putText(frame, f"{current_pred}  ({confidence*100:.0f}%)",
#                     (conf_bar_x + conf_bar_w + 10, conf_bar_y + 12),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

#         # Instructions
#         cv2.putText(frame, "BACKSPACE = remove last word | C = clear all | Q = quit",
#                     (10, h - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

#         cv2.imshow("ASL Real-Time", frame)

#         key = cv2.waitKey(10) & 0xFF
#         if key == ord('q'):
#             break
#         elif key == 8:  # Backspace -> remove last word from sentence
#             if sentence_words:
#                 sentence_words.pop()
#             locked       = False
#             locked_timer = 0
#             current_pred = "..."
#             confidence   = 0.0
#             status       = "idle"
#             status_timer = 0
#             buffer_fill  = 0.0
#             sequence.clear()
#             prediction_probs.clear()
#         elif key == ord('c'):  # Clear entire sentence
#             sentence_words = []
#             locked       = False
#             locked_timer = 0
#             current_pred = "..."
#             confidence   = 0.0
#             status       = "idle"
#             sequence.clear()
#             prediction_probs.clear()

# cap.release()
# cv2.destroyAllWindows()






































































import cv2
import time
import threading
import numpy as np
import mediapipe as mp
import torch
import torch.nn as nn
from collections import deque

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
SENTENCES = [
    "idle",
    "My",
    "name",
    "is",
    "you",
    "how are",
    "hello",
    "I",
    "love",
    "need",
    "water",
    "what",
]

SEQUENCE_LENGTH      = 30
FEATURE_SIZE         = 258
CONFIDENCE_THRESHOLD = 0.70
LOW_CONF_THRESHOLD   = 0.40
MODEL_PATH           = "bilstm.pth"
HIDDEN_SIZE          = 64
NUM_LAYERS           = 2
DROPOUT              = 0.4
MOTION_GATE          = 0.01
PRED_HISTORY_LEN     = 2          # FIX: 3 -> 2 (less waiting for consensus)
LOCK_DISPLAY_SECONDS = 0.6        # FIX: was 45 frames (~1.5s), now time-based & shorter
MODEL_COMPLEXITY     = 0          # FIX: 0 = fastest holistic model
CAM_WIDTH            = 640        # FIX: cap resolution, higher res = slower, no accuracy gain
CAM_HEIGHT            = 480

# ─────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────
class ASLLSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes, dropout):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True
        )
        self.dropout = nn.Dropout(dropout)
        self.fc1     = nn.Linear(hidden_size * 2, 64)
        self.relu    = nn.ReLU()
        self.fc2     = nn.Linear(64, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.dropout(out)
        out = self.relu(self.fc1(out))
        return self.fc2(out)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = ASLLSTMModel(FEATURE_SIZE, HIDDEN_SIZE, NUM_LAYERS, len(SENTENCES), DROPOUT).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
print(f"[INFO] Model loaded from {MODEL_PATH} on {device}")

# ─────────────────────────────────────────────
# MEDIAPIPE
# ─────────────────────────────────────────────
mp_holistic = mp.solutions.holistic
mp_drawing  = mp.solutions.drawing_utils

def mediapipe_detection(frame, model_mp):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    results = model_mp.process(rgb)
    rgb.flags.writeable = True
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), results

def draw_landmarks(frame, results):
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

def extract_keypoints(results):
    LEFT_SHOULDER  = 11
    RIGHT_SHOULDER = 12

    pose = np.array([[lm.x, lm.y, lm.z, lm.visibility]
                     for lm in results.pose_landmarks.landmark]) \
           if results.pose_landmarks else np.zeros((33, 4))

    if results.pose_landmarks:
        left_sh  = pose[LEFT_SHOULDER, :3]
        right_sh = pose[RIGHT_SHOULDER, :3]
        center   = (left_sh + right_sh) / 2.0
        shoulder_dist = np.linalg.norm(left_sh - right_sh)
        if shoulder_dist < 1e-6:
            shoulder_dist = 1.0
    else:
        center = np.zeros(3)
        shoulder_dist = 1.0

    pose_norm = np.concatenate(
        [(pose[:, :3] - center) / shoulder_dist, pose[:, 3:4]], axis=1
    )

    if results.left_hand_landmarks:
        lh = np.array([[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks.landmark])
        lh = ((lh - center) / shoulder_dist).flatten()
    else:
        lh = np.zeros(63)

    if results.right_hand_landmarks:
        rh = np.array([[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks.landmark])
        rh = ((rh - center) / shoulder_dist).flatten()
    else:
        rh = np.zeros(63)

    return np.concatenate([pose_norm.flatten(), lh, rh])  # 258 total


# ─────────────────────────────────────────────
# FIX: THREADED CAMERA CAPTURE
# Camera read chalti rehti hai background thread mein, taake
# model inference / mediapipe processing camera ko block na kare.
# Isse dropped frames kam hote hain aur UI zyada smooth lagti hai.
# ─────────────────────────────────────────────
class ThreadedCamera:
    def __init__(self, src=0, width=CAM_WIDTH, height=CAM_HEIGHT):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.ret, self.frame = self.cap.read()
        self.lock = threading.Lock()
        self.stopped = False
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            with self.lock:
                self.ret, self.frame = ret, frame

    def read(self):
        with self.lock:
            return self.ret, self.frame.copy() if self.frame is not None else None

    def isOpened(self):
        return self.cap.isOpened()

    def release(self):
        self.stopped = True
        self.thread.join(timeout=1)
        self.cap.release()


# ─────────────────────────────────────────────
# STATE
# ─────────────────────────────────────────────
sequence         = deque(maxlen=SEQUENCE_LENGTH)
prediction_probs = deque(maxlen=PRED_HISTORY_LEN)
current_pred     = "..."
confidence       = 0.0
sentence_words   = []     # the actual sentence being built
prev_keypoints   = None
locked           = False
lock_start_time  = 0.0
buffer_fill      = 0.0
status           = "idle"

# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────
cap = ThreadedCamera(0)

with mp_holistic.Holistic(
    model_complexity=MODEL_COMPLEXITY,          # FIX: fastest holistic variant
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    refine_face_landmarks=False
) as holistic:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        frame, results = mediapipe_detection(frame, holistic)
        draw_landmarks(frame, results)

        kp = extract_keypoints(results)

        motion = np.mean(np.abs(kp - prev_keypoints)) if prev_keypoints is not None else 0
        prev_keypoints = kp.copy()

        pred_idx = None

        # ── Prediction logic ──
        if not locked:
            sequence.append(kp)
            buffer_fill = len(sequence) / SEQUENCE_LENGTH

            if len(sequence) == SEQUENCE_LENGTH and motion > MOTION_GATE:
                input_tensor = torch.tensor(
                    np.array(sequence), dtype=torch.float32
                ).unsqueeze(0).to(device)

                with torch.no_grad():
                    probs      = torch.softmax(model(input_tensor), dim=1)[0].cpu().numpy()
                    pred_idx   = int(np.argmax(probs))
                    confidence = float(probs[pred_idx])

                prediction_probs.append(probs)

                if len(prediction_probs) == prediction_probs.maxlen:
                    avg_probs  = np.mean(np.array(prediction_probs), axis=0)
                    avg_idx    = int(np.argmax(avg_probs))
                    avg_conf   = float(avg_probs[avg_idx])
                    preds_list = [int(np.argmax(p)) for p in prediction_probs]

                    top3 = np.argsort(avg_probs)[::-1][:3]
                    print("\n--------------------")
                    for idx in top3:
                        print(f"{SENTENCES[idx]} : {avg_probs[idx]:.3f}")
                    print("--------------------")

                    if (avg_conf >= CONFIDENCE_THRESHOLD) or (len(set(preds_list)) == 1):
                        current_pred    = SENTENCES[avg_idx]
                        locked          = True
                        lock_start_time = time.time()   # FIX: time-based lock
                        prediction_probs.clear()
                        status = "locked"

                        # Sirf high confidence pe add karo, consensus pe nahi
                        if current_pred != "idle" and avg_conf >= CONFIDENCE_THRESHOLD:
                            if not sentence_words or sentence_words[-1] != current_pred:
                                sentence_words.append(current_pred)

                    else:
                        status = "buffering"
                        if confidence >= LOW_CONF_THRESHOLD:
                            current_pred = f"{SENTENCES[pred_idx]}? ({confidence*100:.0f}%)"
                        else:
                            current_pred = "..."
            else:
                status = "buffering"

        else:
            buffer_fill = 1.0
            # FIX: time-based unlock instead of frame-count based
            if (time.time() - lock_start_time) >= LOCK_DISPLAY_SECONDS:
                locked = False
                prediction_probs.clear()
                sequence.clear()
                status = "idle"
                current_pred = "..."
                confidence = 0.0

        # ─────────────────────────────────────
        # UI
        # ─────────────────────────────────────
        h, w = frame.shape[:2]

        # Top bar
        cv2.rectangle(frame, (0, 0), (w, 60), (50, 50, 50), -1)
        cv2.putText(frame, "ASL Sentence Builder", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        if locked:
            cv2.putText(frame, "LOCKED", (w - 120, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # Buffer progress bar
        if not locked:
            bar_x, bar_y, bar_w, bar_h = 10, 70, 300, 18
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (90, 90, 90), -1)
            fill_w    = int(bar_w * buffer_fill)
            bar_color = (0, 200, 255) if status == "buffering" else (120, 120, 120)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_color, -1)
            cv2.putText(frame, f"Capturing: {int(buffer_fill*100)}%", (bar_x, bar_y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Status label
        status_text = {
            "idle":           "Waiting for next sign...",
            "buffering":      "Reading your sign...",
            "low_confidence": "Not confident - please repeat",
            "locked":         "Word added!"
        }.get(status, "")
        status_color = {
            "idle":           (180, 180, 180),
            "buffering":      (0, 200, 255),
            "low_confidence": (0, 140, 255),
            "locked":         (0, 255, 0)
        }.get(status, (200, 200, 200))
        cv2.putText(frame, status_text, (10, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)

        # ── SENTENCE BAR (the main output) ──
        sentence_text = " ".join(sentence_words) if sentence_words else "..."
        cv2.rectangle(frame, (0, h - 130), (w, h - 100), (20, 20, 20), -1)
        cv2.putText(frame, "Sentence:", (10, h - 108),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 150), 1)

        # Bottom prediction panel
        cv2.rectangle(frame, (0, h - 100), (w, h), (0, 0, 0), -1)
        cv2.putText(frame, sentence_text, (10, h - 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 120), 2)

        # Live single-word prediction + confidence bar (smaller, secondary info)
        conf_bar_x, conf_bar_y, conf_bar_w, conf_bar_h = 10, h - 35, 250, 14
        cv2.rectangle(frame, (conf_bar_x, conf_bar_y),
                      (conf_bar_x + conf_bar_w, conf_bar_y + conf_bar_h), (90, 90, 90), -1)
        conf_fill = int(conf_bar_w * min(confidence, 1.0))
        if confidence >= CONFIDENCE_THRESHOLD:
            conf_color = (0, 255, 0)
        elif confidence >= LOW_CONF_THRESHOLD:
            conf_color = (0, 165, 255)
        else:
            conf_color = (0, 0, 255)
        cv2.rectangle(frame, (conf_bar_x, conf_bar_y),
                      (conf_bar_x + conf_fill, conf_bar_y + conf_bar_h), conf_color, -1)
        cv2.putText(frame, f"{current_pred}  ({confidence*100:.0f}%)",
                    (conf_bar_x + conf_bar_w + 10, conf_bar_y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

        # Instructions
        cv2.putText(frame, "BACKSPACE = remove last word | C = clear all | Q = quit",
                    (10, h - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        cv2.imshow("ASL Real-Time", frame)

        key = cv2.waitKey(1) & 0xFF   # FIX: waitKey(10) -> waitKey(1), less artificial delay per frame
        if key == ord('q'):
            break
        elif key == 8:  # Backspace -> remove last word from sentence
            if sentence_words:
                sentence_words.pop()
            locked         = False
            current_pred   = "..."
            confidence     = 0.0
            status         = "idle"
            buffer_fill    = 0.0
            sequence.clear()
            prediction_probs.clear()
        elif key == ord('c'):  # Clear entire sentence
            sentence_words = []
            locked         = False
            current_pred   = "..."
            confidence     = 0.0
            status         = "idle"
            sequence.clear()
            prediction_probs.clear()

cap.release()
cv2.destroyAllWindows()