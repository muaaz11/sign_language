from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp
import cv2

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
SENTENCES = [
    "idle", "My", "name", "is", "you",
    "how are", "hello", "I", "love",
    "need", "water", "what",
]

SEQUENCE_LENGTH = 30
FEATURE_SIZE    = 258
HIDDEN_SIZE     = 64
NUM_LAYERS      = 2
DROPOUT         = 0.4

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

device = torch.device("cpu")
model  = ASLLSTMModel(FEATURE_SIZE, HIDDEN_SIZE, NUM_LAYERS, len(SENTENCES), DROPOUT).to(device)
model.load_state_dict(torch.load("bilstm.pth", map_location=device))
model.eval()

# ─────────────────────────────────────────────
# MEDIAPIPE
# ─────────────────────────────────────────────
mp_holistic   = mp.solutions.holistic
holistic_model = mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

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

    return np.concatenate([pose_norm.flatten(), lh, rh])

# In-memory sequence buffer per session
# Simple: single user ke liye (FYP demo)
sequence_buffer = []

@app.get("/")
def root():
    return {"status": "ASL API running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    global sequence_buffer

    # Frame receive karo
    contents = await file.read()
    nparr    = np.frombuffer(contents, np.uint8)
    frame    = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        return {"prediction": None, "confidence": 0.0, "error": "Invalid frame"}

    # MediaPipe process
    rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = holistic_model.process(rgb)
    kp      = extract_keypoints(results)

    sequence_buffer.append(kp.tolist())

    if len(sequence_buffer) < SEQUENCE_LENGTH:
        return {
            "prediction": None,
            "confidence": 0.0,
            "buffer_fill": len(sequence_buffer) / SEQUENCE_LENGTH
        }

    # Keep only last 30 frames
    sequence_buffer = sequence_buffer[-SEQUENCE_LENGTH:]

    input_tensor = torch.tensor(
        [sequence_buffer], dtype=torch.float32
    ).to(device)

    with torch.no_grad():
        probs      = torch.softmax(model(input_tensor), dim=1)[0].cpu().numpy()
        pred_idx   = int(np.argmax(probs))
        confidence = float(probs[pred_idx])
        prediction = SENTENCES[pred_idx]

    return {
        "prediction": prediction if prediction != "idle" else None,
        "confidence": round(confidence, 3),
        "buffer_fill": 1.0
    }

@app.post("/reset")
def reset():
    global sequence_buffer
    sequence_buffer = []
    return {"status": "reset"}