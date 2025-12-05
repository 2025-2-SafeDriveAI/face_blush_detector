# src/face/rppg_face.py

import cv2
import numpy as np

LEFT_CHEEK = 187
RIGHT_CHEEK = 411

FACE_OVAL = [
    10,338,297,332,284,251,389,356,454,
    323,361,288,397,365,379,378,400,377,
    152,148,176,149,150,136,172,58,132,
    93,234,127,162,21,54,103,67,109
]

class CheekROIExtractor:
    """
    ROI를 기존보다 크게 잡되,
    skin-mask를 사용해 '얼굴 외부 영역'은 측정되지 않도록 안전하게 처리한다.
    """

    def __init__(
        self,
        roi_scale: float = 0.20,  # 얼굴 폭의 20% → 기존 대비 2배 이상 증가
        min_roi: int = 40,
        max_roi: int = 120,
        offset_y: int = -10,
    ):
        self.roi_scale = roi_scale
        self.min_roi = min_roi
        self.max_roi = max_roi
        self.offset_y = offset_y

    def _clamp(self, v, low, high):
        return max(low, min(v, high))

    def extract_rois(self, frame, lm):
        H, W = frame.shape[:2]

        # ---------------------------------------------------
        # 1) Skin mask 생성
        # ---------------------------------------------------
        pts = np.array(
            [[int(lm[i].x * W), int(lm[i].y * H)] for i in FACE_OVAL],
            dtype=np.int32,
        )
        skin_mask = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(skin_mask, [pts], 255)

        # ---------------------------------------------------
        # 2) 얼굴 폭으로 ROI 크기 결정
        # ---------------------------------------------------
        left_face = int(lm[234].x * W)
        right_face = int(lm[454].x * W)
        face_width = max(1, right_face - left_face)

        roi_size = int(face_width * self.roi_scale)
        roi_size = max(self.min_roi, min(self.max_roi, roi_size))
        half = roi_size // 2

        # ---------------------------------------------------
        # 3) 볼 중심 좌표
        # ---------------------------------------------------
        lx = int(lm[LEFT_CHEEK].x * W)
        ly = int(lm[LEFT_CHEEK].y * H) + self.offset_y

        rx = int(lm[RIGHT_CHEEK].x * W)
        ry = int(lm[RIGHT_CHEEK].y * H) + self.offset_y

        # ---------------------------------------------------
        # 4) Bounding box 생성 함수
        # ---------------------------------------------------
        def bbox(x, y):
            x1 = self._clamp(x - half, 0, W - 1)
            y1 = self._clamp(y - half, 0, H - 1)
            x2 = self._clamp(x1 + roi_size, 0, W)
            y2 = self._clamp(y1 + roi_size, 0, H)
            return (x1, y1, x2, y2)

        l_x1, l_y1, l_x2, l_y2 = bbox(lx, ly)
        r_x1, r_y1, r_x2, r_y2 = bbox(rx, ry)

        # ---------------------------------------------------
        # 5) ROI + skin-mask 적용
        # ---------------------------------------------------
        left_roi = frame[l_y1:l_y2, l_x1:l_x2]
        right_roi = frame[r_y1:r_y2, r_x1:r_x2]

        left_mask = skin_mask[l_y1:l_y2, l_x1:l_x2]
        right_mask = skin_mask[r_y1:r_y2, r_x1:r_x2]

        # 얼굴 외 영역 제거
        left_skin = cv2.bitwise_and(left_roi, left_roi, mask=left_mask)
        right_skin = cv2.bitwise_and(right_roi, right_roi, mask=right_mask)

        # 크기가 0이면 실패 처리
        if left_skin.size == 0 or right_skin.size == 0:
            return np.zeros((0,0,3)), np.zeros((0,0,3)), None, None

        left_bbox = (l_x1, l_y1, l_x2, l_y2)
        right_bbox = (r_x1, r_y1, r_x2, r_y2)

        return left_skin, right_skin, left_bbox, right_bbox
