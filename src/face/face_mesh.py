import cv2
import mediapipe as mp
import numpy as np

class FaceMeshExtractor:
    """
    Mediapipe FaceMesh wrapper
    - get_landmarks(frame_rgb) → mediapipe landmark list or None
    """

    def __init__(
        self,
        max_num_faces=1,
        refine=True,
        det_conf=0.5,
        track_conf=0.5
    ):
        self.mp_face = mp.solutions.face_mesh
        self.face_mesh = self.mp_face.FaceMesh(
            max_num_faces=max_num_faces,
            refine_landmarks=refine,
            min_detection_confidence=det_conf,
            min_tracking_confidence=track_conf,
        )

    def get_landmarks(self, rgb_frame):
        """
        입력: RGB frame (BGR 아님)
        출력: face landmark list 또는 None
        """
        results = self.face_mesh.process(rgb_frame)

        if results.multi_face_landmarks:
            return results.multi_face_landmarks[0].landmark

        return None
