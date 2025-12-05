# scripts/0_prepare_data/prepare_ubfc_windows.py
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import os
import cv2
import numpy as np
import mediapipe as mp
from src.face.face_mesh import FaceMeshExtractor
from src.face.rppg_face import CheekROIExtractor
from src.rppg.rppg_extractor import POSRPPGExtractor, compute_window_amplitude

OUTPUT_PATH = "data/UBFC_features.npy"
WINDOW = 150  # 5 sec @ 30FPS

face_mesh = FaceMeshExtractor()
roi_extractor = CheekROIExtractor(roi_scale=0.20)  # ★ 실시간과 동일

def process_video(path):
    cap = cv2.VideoCapture(path)
    fs = cap.get(cv2.CAP_PROP_FPS)
    if fs <= 0:
        fs = 30

    rppg = POSRPPGExtractor(fs=fs)
    rgb_buffer = []
    r_buffer = []

    feats = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        lm = face_mesh.get_landmarks(rgb)
        if lm is None:
            continue

        left_skin, right_skin, _, _ = roi_extractor.extract_rois(frame, lm)
        if left_skin.size == 0 or right_skin.size == 0:
            continue

        # ROI 정렬
        H = min(left_skin.shape[0], right_skin.shape[0])
        W = min(left_skin.shape[1], right_skin.shape[1])
        left_skin = left_skin[:H, :W]
        right_skin = right_skin[:H, :W]

        merged = np.concatenate([left_skin, right_skin], axis=1)
        mean_rgb = merged.reshape(-1, 3).mean(axis=0)

        rgb_buffer.append(mean_rgb)
        r_buffer.append(mean_rgb[0])

        if len(rgb_buffer) > WINDOW:
            rgb_buffer = rgb_buffer[-WINDOW:]
            r_buffer = r_buffer[-WINDOW:]

        # window 완성
        if len(rgb_buffer) == WINDOW:
            rgb_ts = np.array(rgb_buffer)
            amp = compute_window_amplitude(rppg.extract(rgb_ts))
            mean_R = float(np.mean(r_buffer))
            std_R  = float(np.std(r_buffer))
            feats.append([amp, mean_R, std_R])

    cap.release()
    return feats


def main():
    base = "data/UBFC-rPPG/"
    all_feats = []

    for subject in sorted(os.listdir(base)):
        vid_path = os.path.join(base, subject, "vid.avi")
        if not os.path.exists(vid_path):
            continue

        print("[INFO] Processing", vid_path)
        feats = process_video(vid_path)
        all_feats.extend(feats)

    all_feats = np.array(all_feats, dtype=np.float32)
    print("[INFO] Final features shape:", all_feats.shape)
    np.save(OUTPUT_PATH, all_feats)
    print("[INFO] Saved to", OUTPUT_PATH)

if __name__ == "__main__":
    main()
