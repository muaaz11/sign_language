import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
SENTENCES = [
   "idle",
   "My",
   "name",
   "is",
   "YOU",
   "how are",
   "hello",
   "I",
   "love",
   "need",
   "water",
   "what",
]

DATA_DIR        = "final_data"
NUM_SAMPLES     = 100
SEQUENCE_LENGTH = 30
FEATURE_SIZE = 258
HIDDEN_SIZE  = 64
NUM_LAYERS   = 2
EPOCHS       = 80
DROPOUT      = 0.4
BATCH_SIZE  = 16
LR          = 0.001

# MODEL_PATH  = "asl_final_lstm.pth"
MODEL_PATH  = "bilstm.pth"

# ─────────────────────────────────────────────
# LABEL MAP
# ─────────────────────────────────────────────
label_map = {sentence: idx for idx, sentence in enumerate(SENTENCES)}
print("[INFO] Label map:", label_map)

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
sequences, labels = [], []

for sentence in SENTENCES:
    for sample_num in range(NUM_SAMPLES):
        window = []
        sample_ok = True
        for frame_num in range(SEQUENCE_LENGTH):
            path = os.path.join(DATA_DIR, sentence, str(sample_num), f"{frame_num}.npy")
            if not os.path.exists(path):
                print(f"[WARN] Missing: {path} — skipping sample")
                sample_ok = False
                break
            window.append(np.load(path))
        if sample_ok:
            sequences.append(window)
            labels.append(label_map[sentence])

X = np.array(sequences, dtype=np.float32)   # (N, 30, 1662)
y = np.array(labels,    dtype=np.int64)      # (N,)

print(f"[INFO] Dataset shape: X={X.shape}, y={y.shape}")

# ─────────────────────────────────────────────
# TRAIN / TEST SPLIT
# ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"[INFO] Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# ─────────────────────────────────────────────
# PYTORCH DATASET
# ─────────────────────────────────────────────
class ASLDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X)
        self.y = torch.tensor(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_loader = DataLoader(ASLDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(ASLDataset(X_test,  y_test),  batch_size=BATCH_SIZE, shuffle=False)

# ─────────────────────────────────────────────
# LSTM MODEL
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
        self.dropout  = nn.Dropout(dropout)
        self.fc1      = self.fc1 = nn.Linear(hidden_size * 2, 64)
        self.relu     = nn.ReLU()
        self.fc2      = nn.Linear(64, num_classes)

    def forward(self, x):
        # x: (batch, seq_len, features)
        out, _ = self.lstm(x)
        out = out[:, -1, :]        # take last timestep
        out = self.dropout(out)
        out = self.relu(self.fc1(out))
        out = self.fc2(out)
        return out

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {device}")

model = ASLLSTMModel(
    input_size  = FEATURE_SIZE,
    hidden_size = HIDDEN_SIZE,
    num_layers  = NUM_LAYERS,
    num_classes = len(SENTENCES),
    dropout     = DROPOUT
).to(device)

print(model)

# ─────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
train_losses, val_losses = [], []
train_accs,   val_accs   = [], []

best_val_acc = 0.0

for epoch in range(EPOCHS):
    # ── Train ──
    model.train()
    total_loss, correct, total = 0, 0, 0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct += (preds == y_batch).sum().item()
        total   += y_batch.size(0)

    train_loss = total_loss / len(train_loader)
    train_acc  = correct / total

    # ── Validate ──
    model.eval()
    val_loss_total, val_correct, val_total = 0, 0, 0
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            val_loss_total += loss.item()
            preds = outputs.argmax(dim=1)
            val_correct += (preds == y_batch).sum().item()
            val_total   += y_batch.size(0)

    val_loss = val_loss_total / len(test_loader)
    val_acc  = val_correct / val_total

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accs.append(train_acc)
    val_accs.append(val_acc)

    scheduler.step(val_loss)

    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{EPOCHS}] "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), MODEL_PATH)

print(f"\n[DONE] Best Val Accuracy: {best_val_acc:.4f}")
print(f"[SAVED] Model → {MODEL_PATH}")

# ─────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

all_preds, all_labels = [], []
with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(device)
        outputs = model(X_batch)
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(y_batch.numpy())

print("\n[CLASSIFICATION REPORT]")
print(classification_report(all_labels, all_preds, target_names=SENTENCES))

# ── Confusion Matrix ──
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=SENTENCES, yticklabels=SENTENCES)
plt.title("Confusion Matrix")
plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()
print("[SAVED] confusion_matrix.png")

# ── Training Curves ──
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(train_losses, label="Train Loss")
axes[0].plot(val_losses,   label="Val Loss")
axes[0].set_title("Loss")
axes[0].set_xlabel("Epoch")
axes[0].legend()

axes[1].plot(train_accs, label="Train Acc")
axes[1].plot(val_accs,   label="Val Acc")
axes[1].set_title("Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].legend()

plt.tight_layout()
plt.savefig("training_curves.png", dpi=150)
plt.show()
print("[SAVED] training_curves.png")
