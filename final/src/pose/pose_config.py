"""
pose_config.py
--------------
Configuration for MediaPipe Pose Landmarker.
Allows seamless switching between 'full' (real-time webcam) and 'heavy' (high-precision).
"""

from dataclasses import dataclass
from pathlib import Path
from ..utils.paths import get_model_path

# Global default configuration variable
# Switch to "heavy" for offline or research comparison
POSE_MODEL: str = "full"


@dataclass
class PoseConfig:
    """
    Configuration parameters for MediaPipe PoseLandmarker.
    """
    model_type: str = "full"
    num_poses: int = 1
    min_pose_detection_confidence: float = 0.5
    min_pose_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    running_mode: str = "VIDEO"  # Options: 'IMAGE' or 'VIDEO'

    @property
    def model_path(self) -> Path:
        """Returns verified pathlib path to the model task file."""
        return get_model_path(self.model_type)

    def validate(self) -> bool:
        """Checks whether the requested model task file exists on disk."""
        return self.model_path.exists()
