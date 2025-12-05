import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import cv2
import numpy as np
import torch
import time

# ---- 새 경로 기반 import ----
from src.face.face_mesh import FaceMeshExtractor
from src.face.rppg_face import CheekROIExtractor
from src.models.oneclass_autoencoder import FlushingAutoencoder
from src.rppg.rppg_extractor import POSRPPGExtractor, compute_window_amplitude


# ============================
# UBFC 영상 경로
# ============================
VIDEO_PATH = "data/UBFC-rPPG/subject16/vid.avi"

SCALER_PATH = "models/autoencoder_scaler.npz"
MODEL_PATH = "models/autoencoder_flushing.pt"
ERROR_STATS_PATH = "models/autoencoder_error_stats.npz"


def main():

    # ============ 파일 체크 ============
    if not os.path.exists(VIDEO_PATH):
        print(f"[ERROR] VIDEO_PATH not found: {VIDEO_PATH}")
        return

    if not (os.path.exists(SCALER_PATH) and os.path.exists(MODEL_PATH) and os.path.exists(ERROR_STATS_PATH)):
        print("[ERROR] Autoencoder 관련 파일이 없습니다.")
        return

    # ============ 스케일러, 모델, threshold 로드 ============
    scaler = np.load(SCALER_PATH)
    mean = scaler["mean"]
    std = scaler["std"]

    stats = np.load(ERROR_STATS_PATH)
    err_mean = stats["mean"]
    err_std = stats["std"]
    threshold = err_mean + 2 * err_std

    print(f"[INFO] Loaded scaler & model. Threshold = {threshold:.4f}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    autoenc = FlushingAutoencoder(input_dim=len(mean)).to(device)
    autoenc.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    autoenc.eval()

    # ============ FaceMesh & ROI Extractor ============
    face_mesh_extractor = FaceMeshExtractor()
    roi_extractor = CheekROIExtractor()

    # ============ 비디오 열기 ============
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {VIDEO_PATH}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30
    print(f"[INFO] Video FPS: {fps:.1f}")

    rppg = POSRPPGExtractor(fs=fps)

    # ============ Feature Buffer ============
    FRAME_WINDOW = 150
    rgb_buffer = []
    r_buffer = []

    prev_time = time.time()
    frame_idx = 0

    print("[INFO] UBFC Replay + Flushing Detection Started")
    print("Press 'q' to quit.")

    while True:

        ret, frame = cap.read()
        if not ret:
            print("[INFO] Video ended.")
            break

        frame_idx += 1
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # ============================
        # 1) Face landmarks
        # ============================
        lm = face_mesh_extractor.get_landmarks(rgb)
        flushing_text = "Detecting..."
        color = (255, 255, 255)
        recon_err = None

        if lm is not None:

            # ============================
            # 2) Cheek ROI 추출 (통합 버전)
            # ============================
            # NEW (정상)
            left_skin, right_skin, l_box, r_box = roi_extractor.extract_rois(frame, lm)


            if left_skin.size > 0 and right_skin.size > 0:

                # ROI 크기 차이 있을 경우 조정 (UBFC 영상 안정화용)
                h1, w1 = left_skin.shape[:2]
                h2, w2 = right_skin.shape[:2]
                H = min(h1, h2)
                W = min(w1, w2)

                left_skin = left_skin[:H, :W]
                right_skin = right_skin[:H, :W]

                # ============================
                # 3) RGB Mean 계산
                # ============================
                merged = np.concatenate([left_skin, right_skin], axis=1)
                mean_rgb = merged.reshape(-1, 3).mean(axis=0)

                rgb_buffer.append(mean_rgb)
                r_buffer.append(mean_rgb[0])

                # buffer 유지
                if len(rgb_buffer) > FRAME_WINDOW:
                    rgb_buffer = rgb_buffer[-FRAME_WINDOW:]
                    r_buffer = r_buffer[-FRAME_WINDOW:]

                # ============================
                # 4) Autoencoder 추론
                # ============================
                if len(rgb_buffer) == FRAME_WINDOW:
                    rgb_ts = np.array(rgb_buffer)
                    bvp = rppg.extract(rgb_ts)
                    amp = compute_window_amplitude(bvp)

                    mean_R = float(np.mean(r_buffer))
                    std_R = float(np.std(r_buffer))

                    feat = np.array([amp, mean_R, std_R], dtype=np.float32)

                    # 정규화
                    feat_norm = (feat - mean) / (std + 1e-8)
                    feat_tensor = torch.tensor(feat_norm, dtype=torch.float32, device=device).unsqueeze(0)

                    with torch.no_grad():
                        recon, _ = autoenc(feat_tensor)
                        recon_err = torch.mean((feat_tensor - recon) ** 2).item()

                    # ============================
                    # 5) FLUSHING 여부 판단
                    # ============================
                    if recon_err < threshold:
                        flushing_text = "FLUSHING (UBFC-like)"
                        color = (0, 255, 0)
                    else:
                        flushing_text = "NON-FLUSHING (Anomaly)"
                        color = (0, 0, 255)

                # ============================
                # 6) ROI 시각화 (옵션)
                # ============================
                # CheekROIExtractor는 bbox를 반환하지 않으므로
                # 원한다면 rppg_face.py에서 bounding box도 반환하도록 확장 가능.
                big_left = cv2.resize(left_skin, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
                bh, bw = big_left.shape[:2]
                frame[h - bh - 10:h - 10, 10:10 + bw] = big_left

        # ============================
        # FPS / 정보 표시
        # ============================
        cur = time.time()
        fps_now = 1.0 / (cur - prev_time)
        prev_time = cur

        cv2.putText(frame, f"Frame: {frame_idx}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.putText(frame, f"FPS: {fps_now:.1f}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.putText(frame, flushing_text, (10, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        if recon_err is not None:
            cv2.putText(frame, f"ReconErr: {recon_err:.4f}", (10, 115),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

        cv2.imshow("UBFC Replay + Flushing Detection", frame)

        if cv2.waitKey(int(1000 / fps)) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Done.")


if __name__ == "__main__":
    main()
