"""
pose_detector.py
----------------
Modular MediaPipe Pose Detector class.
Handles model loading, single image inference, and video stream tracking.
"""

import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from .pose_config import PoseConfig, POSE_MODEL

# Landmark Index Mapping for Academic & Body Tracking Reference
LANDMARK_NAMES = {
    0: "nose",
    1: "left_eye_inner", 2: "left_eye", 3: "left_eye_outer",
    4: "right_eye_inner", 5: "right_eye", 6: "right_eye_outer",
    7: "left_ear", 8: "right_ear",
    9: "mouth_left", 10: "mouth_right",
    11: "left_shoulder", 12: "right_shoulder",
    13: "left_elbow", 14: "right_elbow",
    15: "left_wrist", 16: "right_wrist",
    17: "left_pinky", 18: "right_pinky",
    19: "left_index", 20: "right_index",
    21: "left_thumb", 22: "right_thumb",
    23: "left_hip", 24: "right_hip",
    25: "left_knee", 26: "right_knee",
    27: "left_ankle", 28: "right_ankle",
    29: "left_heel", 30: "right_heel",
    31: "left_foot_index", 32: "right_foot_index",
}


class MediaPipePoseDetector:
    """
    Reusable pose detector wrapping MediaPipe PoseLandmarker task.
    """

    def __init__(self, config: Optional[PoseConfig] = None):
        if config is None:
            config = PoseConfig(model_type=POSE_MODEL)
        self.config = config
        self.landmarker = None
        self._timestamp_ms = 0
        self._initialize_detector()

    def _initialize_detector(self):
        """Initializes the MediaPipe Landmarker from task model asset."""
        model_path = self.config.model_path
        if not model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe pose landmarker model not found at: {model_path}. "
                f"Please ensure pose_landmarker_{self.config.model_type}.task exists in Models/."
            )

        BaseOptions = python.BaseOptions
        PoseLandmarker = vision.PoseLandmarker
        PoseLandmarkerOptions = vision.PoseLandmarkerOptions
        RunningMode = vision.RunningMode

        running_mode = (
            RunningMode.VIDEO
            if self.config.running_mode.upper() == "VIDEO"
            else RunningMode.IMAGE
        )

        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=running_mode,
            num_poses=self.config.num_poses,
            min_pose_detection_confidence=self.config.min_pose_detection_confidence,
            min_pose_presence_confidence=self.config.min_pose_presence_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )

        self.landmarker = PoseLandmarker.create_from_options(options)

    def detect_image(self, image_bgr: np.ndarray) -> Optional[Any]:
        """
        Detects pose landmarks in a static BGR image.
        """
        rgb_frame = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        if self.config.running_mode.upper() == "VIDEO":
            self._timestamp_ms += 33
            result = self.landmarker.detect_for_video(mp_image, self._timestamp_ms)
        else:
            result = self.landmarker.detect(mp_image)

        if result and result.pose_landmarks:
            return result.pose_landmarks[0]
        return None

    def detect_frame(self, frame_bgr: np.ndarray, timestamp_ms: Optional[int] = None) -> Optional[Any]:
        """
        Detects pose landmarks for a live video frame with incremental timestamp.
        """
        if timestamp_ms is not None:
            self._timestamp_ms = timestamp_ms
        else:
            self._timestamp_ms += 33

        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self.landmarker.detect_for_video(mp_image, self._timestamp_ms)

        if result and result.pose_landmarks:
            return result.pose_landmarks[0]
        return None

    @staticmethod
    def extract_named_landmarks(
        landmarks: Any, image_shape: Tuple[int, int, int]
    ) -> Dict[str, Dict[str, Any]]:
        """
        Extracts named landmarks with both normalized coordinates and pixel coordinates.
        image_shape: (height, width, channels)
        """
        h, w, _ = image_shape
        named_landmarks = {}

        for idx, lm in enumerate(landmarks):
            name = LANDMARK_NAMES.get(idx, f"landmark_{idx}")
            pixel_x = int(lm.x * w)
            pixel_y = int(lm.y * h)
            named_landmarks[name] = {
                "id": idx,
                "norm_x": float(lm.x),
                "norm_y": float(lm.y),
                "norm_z": float(getattr(lm, "z", 0.0)),
                "pixel_x": pixel_x,
                "pixel_y": pixel_y,
                "visibility": float(getattr(lm, "visibility", 1.0)),
                "presence": float(getattr(lm, "presence", 1.0)),
            }

        return named_landmarks

    @staticmethod
    def get_key_coordinates_dict(
        named_landmarks: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Tuple[int, int]]:
        """
        Returns simple dict of landmark_name -> (pixel_x, pixel_y) for drawing.
        """
        return {
            name: (data["pixel_x"], data["pixel_y"])
            for name, data in named_landmarks.items()
        }

    def close(self):
        """Releases the MediaPipe Landmarker instance."""
        if self.landmarker:
            self.landmarker.close()
            self.landmarker = None
