import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import cv2
import numpy as np
import torch
import time
from collections import deque

from src.face.face_mesh import FaceMeshExtractor
from src.face.rppg_face import CheekROIExtractor
from src.models.oneclass_autoencoder import FlushingAutoencoder
from src.rppg.rppg_extractor import POSRPPGExtractor, compute_window_amplitude


# ======================================================
# Gamma correction function
# ======================================================
def adjust_gamma(image, gamma=2.0):
    inv = 1.0 / gamma
    table = (np.arange(256) / 255.0) ** inv * 255
    table = np.clip(table, 0, 255).astype("uint8")
    return cv2.LUT(image, table)


# ======================================================
# Load model + scaler
# ======================================================
scaler = np.load("models/autoencoder_scaler.npz")
mean = scaler["mean"]
std  = scaler["std"]

err_stats = np.load("models/autoencoder_error_stats.npz")
THRESHOLD = err_stats["mean"] + 2 * err_stats["std"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = FlushingAutoencoder(input_dim=3).to(device)
model.load_state_dict(torch.load("models/autoencoder_flushing.pt", map_location=device))
model.eval()


# ======================================================
# FaceMesh + ROI
# ======================================================
face_mesh = FaceMeshExtractor()
roi_extractor = CheekROIExtractor(roi_scale=0.20)

FRAME_WINDOW = 150
rgb_buffer = []
r_buffer = []

last_status_text  = "Detecting..."
last_status_color = (255, 255, 255)
last_err_text     = "ERR: ---"

SMOOTH_ALPHA = 0.9
smooth_err = None

decision_history = deque(maxlen=3)
stable_flushing = 0

# 🔥 Hybrid threshold 추가
RED_THRESHOLD = 140  # 필요 시 조정 (130~165 범위 추천)


# ======================================================
# Webcam
# ======================================================
cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("웹캠 오류")
    exit()

cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
cap.set(cv2.CAP_PROP_AUTO_WB, 1)

rppg = POSRPPGExtractor(fs=30)
prev_time = time.time()


# ======================================================
# Main Loop
# ======================================================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    display_frame = frame.copy()

    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    lm = face_mesh.get_landmarks(rgb)

    l_box = r_box = None

    if lm is not None:
        left_skin, right_skin, l_box, r_box = roi_extractor.extract_rois(frame, lm)

        if left_skin.size > 0 and right_skin.size > 0:

            # --- ROI gamma only ---
            left_skin_g  = adjust_gamma(left_skin, gamma=2.0)
            right_skin_g = adjust_gamma(right_skin, gamma=2.0)

            H = min(left_skin_g.shape[0], right_skin_g.shape[0])
            W = min(left_skin_g.shape[1], right_skin_g.shape[1])
            left_skin_g  = left_skin_g[:H, :W]
            right_skin_g = right_skin_g[:H, :W]

            merged = np.concatenate([left_skin_g, right_skin_g], axis=1)
            mean_rgb = merged.reshape(-1, 3).mean(axis=0)

            rgb_buffer.append(mean_rgb)
            r_buffer.append(mean_rgb[0])

            if len(rgb_buffer) == FRAME_WINDOW:
                rgb_ts = np.array(rgb_buffer)

                amp = compute_window_amplitude(rppg.extract(rgb_ts))
                mean_R = float(np.mean(r_buffer))
                std_R  = float(np.std(r_buffer))

                feat = np.array([amp, mean_R, std_R], np.float32)
                feat_norm = (feat - mean) / (std + 1e-8)
                feat_tensor = torch.tensor(feat_norm, dtype=torch.float32).to(device)

                with torch.no_grad():
                    recon, _ = model(feat_tensor)
                    err = torch.mean((feat_tensor - recon) ** 2).item()

                # ----- smoothing -----
                if smooth_err is None:
                    smooth_err = err
                else:
                    smooth_err = SMOOTH_ALPHA * smooth_err + (1 - SMOOTH_ALPHA) * err

                # =====================================================
                # 🔥 Hybrid flushing detection (AE + redness)
                # =====================================================
                ae_flush = (smooth_err < THRESHOLD)
                is_red = (mean_R > RED_THRESHOLD)
                hybrid_flush = int(ae_flush or is_red)

                decision_history.append(hybrid_flush)
                stable_flushing = 1 if sum(decision_history) > len(decision_history)/2 else 0

                if stable_flushing == 1:
                    last_status_text  = "FLUSHING (Hybrid)"
                    last_status_color = (0, 255, 0)
                else:
                    last_status_text  = "NON-FLUSHING"
                    last_status_color = (0, 0, 255)

                last_err_text = f"ERR: {smooth_err:.4f}"

                print(f"[WINDOW] amp={amp:.3f}, mean_R={mean_R:.1f}, std_R={std_R:.2f}, "
                      f"err={err:.4f}, smooth_err={smooth_err:.4f}, AE={ae_flush}, RED={is_red}")

                rgb_buffer = []
                r_buffer = []

    # ROI box 그리기
    if l_box is not None:
        cv2.rectangle(display_frame, (l_box[0], l_box[1]), (l_box[2], l_box[3]), (0, 255, 0), 2)
    if r_box is not None:
        cv2.rectangle(display_frame, (r_box[0], r_box[1]), (r_box[2], r_box[3]), (0, 255, 0), 2)

    cur = time.time()
    fps = 1 / (cur - prev_time)
    prev_time = cur

    cv2.putText(display_frame, last_status_text, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, last_status_color, 2)
    cv2.putText(display_frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Real-Time Flushing Detection (Hybrid Gamma ROI)", display_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
