import cv2
import numpy as np
import mediapipe as mp
import os

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
SENTENCES = [
    # "YOU",
    # "My",
    # "name",
    # "is",
    # "hello",
    # "how are",
    # "love",
    # "I",
    # "need",
    # "water",
    # "what",
    # "friend" // train karna hai isse 
    # "idle",
]

NUM_SAMPLES       = 100
SEQUENCE_LENGTH   = 30
DATA_DIR          = "final_data"
MOTION_THRESHOLD  = 0.015   # itna motion ho toh recording shuru
IDLE_THRESHOLD    = 0.008   # itna kam motion ho toh ruk jao
IDLE_FRAMES       = 15      # kitne frames tak motion na ho toh "idle" mano
COOLDOWN_FRAMES   = 30      # ek sample ke baad kitna wait karo

# ─────────────────────────────────────────────
# MEDIAPIPE SETUP
# ─────────────────────────────────────────────
mp_holistic = mp.solutions.holistic
mp_drawing  = mp.solutions.drawing_utils

def mediapipe_detection(frame, model):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    results = model.process(rgb)
    rgb.flags.writeable = True
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), results

def draw_landmarks(frame, results):
    if results.face_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.face_landmarks, mp_holistic.FACEMESH_CONTOURS,
            mp_drawing.DrawingSpec(color=(80, 110, 10),  thickness=1, circle_radius=1),
            mp_drawing.DrawingSpec(color=(80, 256, 121), thickness=1, circle_radius=1)
        )
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(80, 22, 10),   thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(80, 44, 121),  thickness=2, circle_radius=2)
        )
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(121, 22, 76),  thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(121, 44, 250), thickness=2, circle_radius=2)
        )
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2)
        )

def extract_keypoints(results):
    LEFT_SHOULDER  = 11
    RIGHT_SHOULDER = 12

    pose = np.array([[lm.x, lm.y, lm.z, lm.visibility]
                     for lm in results.pose_landmarks.landmark]) \
           if results.pose_landmarks else np.zeros((33, 4))

    if results.pose_landmarks:
        left_sh       = pose[LEFT_SHOULDER,  :3]
        right_sh      = pose[RIGHT_SHOULDER, :3]
        center        = (left_sh + right_sh) / 2.0
        shoulder_dist = np.linalg.norm(left_sh - right_sh)
        if shoulder_dist < 1e-6:
            shoulder_dist = 1.0
    else:
        center        = np.zeros(3)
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
# FOLDER SETUP
# ─────────────────────────────────────────────
for sentence in SENTENCES:
    for sample_num in range(NUM_SAMPLES):
        os.makedirs(os.path.join(DATA_DIR, sentence, str(sample_num)), exist_ok=True)

print(f"[INFO] Folder structure ready under '{DATA_DIR}/'")

# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────
cap = cv2.VideoCapture(0)

with mp_holistic.Holistic(min_detection_confidence=0.3, min_tracking_confidence=0.3) as holistic:

    for sentence in SENTENCES:

        # ── Resume check ──
        existing_path = os.path.join(DATA_DIR, sentence)
        complete_samples = 0
        if os.path.exists(existing_path):
            for folder in os.listdir(existing_path):
                folder_path = os.path.join(existing_path, folder)
                if os.path.isdir(folder_path):
                    if len(os.listdir(folder_path)) >= SEQUENCE_LENGTH:
                        complete_samples += 1
        start_from = complete_samples

        if start_from >= NUM_SAMPLES:
            print(f"[SKIP] {sentence}: already complete")
            continue

        if start_from > 0:
            print(f"[RESUME] {sentence}: {start_from} done, resuming from {start_from}")

        # ── "Get Ready" screen before each new word ──
        ready_timer = 0
        while ready_timer < 90:   # ~3 seconds at 30fps
            ret, frame = cap.read()
            if not ret:
                break
            frame, results = mediapipe_detection(frame, holistic)
            draw_landmarks(frame, results)

            cv2.rectangle(frame, (0, 0), (frame.shape[1], 60), (30, 30, 30), -1)
            cv2.putText(frame, f"Next word: {sentence}", (10, 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.putText(frame, f"Get ready... {3 - ready_timer // 30}",
                        (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
            cv2.putText(frame, "Q = quit", (10, 140),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1)
            cv2.imshow("ASL Data Collection", frame)

            key = cv2.waitKey(33)
            if key == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                print("[INFO] Stopped by user.")
                exit()
            ready_timer += 1

        # ── Per-sample collection ──
        prev_kp      = None
        idle_counter = 0
        recording    = False
        buffer       = []
        cooldown     = 0
        sample_num   = start_from

        while sample_num < NUM_SAMPLES:
            ret, frame = cap.read()
            if not ret:
                break

            frame, results = mediapipe_detection(frame, holistic)
            draw_landmarks(frame, results)
            kp = extract_keypoints(results)

            h, w = frame.shape[:2]

            # ── Cooldown after saving ──
            if cooldown > 0:
                cooldown -= 1
                cv2.rectangle(frame, (0, 0), (w, 60), (0, 100, 0), -1)
                cv2.putText(frame, f"Saved! Next sign ready in {cooldown // 10}s",
                            (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
                cv2.putText(frame, f"{sentence}  |  Sample {sample_num}/{NUM_SAMPLES}",
                            (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 180), 1)
                cv2.imshow("ASL Data Collection", frame)
                cv2.waitKey(33)
                prev_kp = None
                continue

            # ── Motion detection ──
            if prev_kp is not None:
                motion = np.mean(np.abs(kp - prev_kp))
            else:
                motion = 0.0
            prev_kp = kp.copy()

            # ── State machine ──
            if not recording:
                if motion > MOTION_THRESHOLD:
                    recording    = True
                    buffer       = [kp]
                    idle_counter = 0
                    print(f"[REC] {sentence} sample {sample_num + 1} — motion detected ({motion:.4f})")
            else:
                buffer.append(kp)

                if motion < IDLE_THRESHOLD:
                    idle_counter += 1
                else:
                    idle_counter = 0

                # Recording done: either buffer full OR person stopped moving
                if len(buffer) >= SEQUENCE_LENGTH:
                    seq = np.array(buffer[:SEQUENCE_LENGTH])
                    for frame_num, frame_kp in enumerate(seq):
                        save_path = os.path.join(DATA_DIR, sentence, str(sample_num), str(frame_num))
                        np.save(save_path, frame_kp)
                    print(f"[SAVED] {sentence} → Sample {sample_num + 1}/{NUM_SAMPLES}")
                    sample_num += 1
                    recording    = False
                    buffer       = []
                    idle_counter = 0
                    cooldown     = COOLDOWN_FRAMES

            # ── UI ──
            cv2.rectangle(frame, (0, 0), (w, 60), (50, 50, 50), -1)
            cv2.putText(frame, f"{sentence}  |  Sample {sample_num + 1}/{NUM_SAMPLES}",
                        (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

            if recording:
                fill = int(300 * len(buffer) / SEQUENCE_LENGTH)
                cv2.rectangle(frame, (10, 70), (310, 90), (80, 80, 80), -1)
                cv2.rectangle(frame, (10, 70), (10 + fill, 90), (0, 0, 255), -1)
                cv2.putText(frame, f"RECORDING  {len(buffer)}/{SEQUENCE_LENGTH}",
                            (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                cv2.putText(frame, "Waiting for movement...",
                            (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2)

            # Motion meter
            meter_fill = int(300 * min(motion / (MOTION_THRESHOLD * 2), 1.0))
            cv2.rectangle(frame, (10, h - 30), (310, h - 14), (60, 60, 60), -1)
            cv2.rectangle(frame, (10, h - 30), (10 + meter_fill, h - 14),
                          (0, 255, 100) if motion > MOTION_THRESHOLD else (100, 100, 255), -1)
            cv2.putText(frame, f"Motion: {motion:.4f}", (320, h - 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            cv2.putText(frame, "Q = quit", (10, h - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 255), 1)

            cv2.imshow("ASL Data Collection", frame)
            key = cv2.waitKey(10)
            if key == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                print("[INFO] Stopped by user.")
                exit()

        print(f"[DONE] {sentence} complete!")

cap.release()
cv2.destroyAllWindows()
print("\n[DONE] All data collection complete!")
print(f"[INFO] Data saved in: {os.path.abspath(DATA_DIR)}/")