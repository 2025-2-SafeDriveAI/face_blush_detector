import numpy as np

INPUT_PATH = "data/UBFC_features.npy"
OUTPUT_PATH = "data/UBFC_features_clean.npy"

print(f"[INFO] Loading {INPUT_PATH}")
X = np.load(INPUT_PATH)

amp = X[:, 0]
mean_R = X[:, 1]
std_R = X[:, 2]

# Outlier removal rule
mask = (
    (std_R < 8.0) &
    (amp > 1.8) & (amp < 2.8) &
    (mean_R > 100) & (mean_R < 200)
)

X_clean = X[mask]

print(f"[INFO] Original count: {len(X)}")
print(f"[INFO] Clean count:    {len(X_clean)}")
print(f"[INFO] Removed:        {len(X) - len(X_clean)}")

np.save(OUTPUT_PATH, X_clean)
print(f"[INFO] Saved cleaned features to {OUTPUT_PATH}")
