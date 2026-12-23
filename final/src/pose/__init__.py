"""
MediaPipe pose detection and configuration package.
"""

from .pose_config import POSE_MODEL, PoseConfig
from .pose_detector import MediaPipePoseDetector

__all__ = ["POSE_MODEL", "PoseConfig", "MediaPipePoseDetector"]
