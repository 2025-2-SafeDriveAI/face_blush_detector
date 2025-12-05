import sys, os

# 프로젝트 루트 등록
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(PROJECT_ROOT)
print("[INFO] Added to PYTHONPATH:", PROJECT_ROOT)

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# ★ 올바른 경로 (models 폴더 아래에 있으므로!)
from src.models.oneclass_autoencoder import FlushingAutoencoder



# ======================================================================
# Paths
# ======================================================================
SCALER_PATH = "models/autoencoder_scaler.npz"
MODEL_PATH = "models/autoencoder_flushing.pt"
ERROR_STATS_PATH = "models/autoencoder_error_stats.npz"

CLEAN_FEATURE_PATH = "data/UBFC_features_clean.npy"   # ★ clean 데이터 사용!


# ======================================================================
# Dataset
# ======================================================================
class FeatureDataset(Dataset):
    def __init__(self, X):
        self.X = torch.tensor(X, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx]


# ======================================================================
# Training
# ======================================================================
def train():
    os.makedirs("models", exist_ok=True)

    # ----------------------------------------------------------
    # Load Clean UBFC features
    # ----------------------------------------------------------
    print(f"[INFO] Loading clean features: {CLEAN_FEATURE_PATH}")
    X = np.load(CLEAN_FEATURE_PATH)

    print("[INFO] Feature shape:", X.shape)

    # ----------------------------------------------------------
    # Feature scaling
    # ----------------------------------------------------------
    mean = X.mean(axis=0)
    std  = X.std(axis=0) + 1e-8

    np.savez(SCALER_PATH, mean=mean, std=std)
    print("[Scaler Saved]")

    X_norm = (X - mean) / std

    # ----------------------------------------------------------
    # Dataset + Loader
    # ----------------------------------------------------------
    dataset = FeatureDataset(X_norm)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    # ----------------------------------------------------------
    # Model
    # ----------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FlushingAutoencoder(input_dim=3).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # ----------------------------------------------------------
    # Training Loop
    # ----------------------------------------------------------
    EPOCHS = 100
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0

        for xb in loader:
            xb = xb.to(device)

            optimizer.zero_grad()
            recon, _ = model(xb)
            loss = criterion(recon, xb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"[Epoch {epoch:03d}] Loss: {total_loss/len(loader):.6f}")

    # ----------------------------------------------------------
    # Save Model
    # ----------------------------------------------------------
    torch.save(model.state_dict(), MODEL_PATH)
    print("[Model Saved]")

    # ----------------------------------------------------------
    # Compute reconstruction error stats
    # ----------------------------------------------------------
    print("[INFO] Computing reconstruction error statistics…")
    model.eval()
    errors = []

    with torch.no_grad():
        for xb in loader:
            xb = xb.to(device)
            recon, _ = model(xb)
            err = ((xb - recon)**2).mean(dim=1).cpu().numpy()
            errors.extend(err)

    errors = np.array(errors)

    np.savez(ERROR_STATS_PATH,
             mean=float(errors.mean()),
             std=float(errors.std()))

    print("[Error Stats Saved]")
    print(f"Mean recon error: {errors.mean():.6f}")
    print(f"Std recon error:  {errors.std():.6f}")


if __name__ == "__main__":
    train()
