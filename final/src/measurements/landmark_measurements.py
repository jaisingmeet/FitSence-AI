"""
landmark_measurements.py
------------------------
Calculates pixel distances, normalized landmark proportions, and body ratios
from 33 MediaPipe pose landmarks.
Crucial Rule: Raw pixel distances and normalized ratios are NEVER labeled 'cm'.
"""

import math
import numpy as np
from typing import Dict, Any, Tuple, Optional


def calculate_euclidean_distance(
    p1: Tuple[float, float], p2: Tuple[float, float]
) -> float:
    """Calculates 2D Euclidean distance between two points."""
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def compute_pixel_distances(
    named_landmarks: Dict[str, Dict[str, Any]]
) -> Dict[str, float]:
    """
    Computes anatomical distances in RAW PIXELS.
    Explicitly labeled with '_px' suffix to prevent confusion with real-world units.
    """
    def _pt(name: str) -> Optional[Tuple[int, int]]:
        lm = named_landmarks.get(name)
        if lm is None:
            return None
        return (lm["pixel_x"], lm["pixel_y"])

    distances_px: Dict[str, float] = {}

    ls, rs = _pt("left_shoulder"), _pt("right_shoulder")
    lh, rh = _pt("left_hip"), _pt("right_hip")
    le, re = _pt("left_elbow"), _pt("right_elbow")
    lw, rw = _pt("left_wrist"), _pt("right_wrist")
    nose = _pt("nose")
    la, ra = _pt("left_ankle"), _pt("right_ankle")

    # Shoulder width
    if ls and rs:
        distances_px["shoulder_width_px"] = calculate_euclidean_distance(ls, rs)

    # Hip width
    if lh and rh:
        distances_px["hip_width_px"] = calculate_euclidean_distance(lh, rh)

    # Left & Right Torso lengths
    if ls and lh:
        distances_px["left_torso_px"] = calculate_euclidean_distance(ls, lh)
    if rs and rh:
        distances_px["right_torso_px"] = calculate_euclidean_distance(rs, rh)

    # Mid-shoulder to mid-hip (spine torso length)
    if ls and rs and lh and rh:
        mid_shoulder = ((ls[0] + rs[0]) / 2.0, (ls[1] + rs[1]) / 2.0)
        mid_hip = ((lh[0] + rh[0]) / 2.0, (lh[1] + rh[1]) / 2.0)
        distances_px["torso_length_px"] = calculate_euclidean_distance(mid_shoulder, mid_hip)

    # Arm segments (upper arm and forearm)
    if ls and le:
        distances_px["left_upper_arm_px"] = calculate_euclidean_distance(ls, le)
    if le and lw:
        distances_px["left_forearm_px"] = calculate_euclidean_distance(le, lw)
    if rs and re:
        distances_px["right_upper_arm_px"] = calculate_euclidean_distance(rs, re)
    if re and rw:
        distances_px["right_forearm_px"] = calculate_euclidean_distance(re, rw)

    # Average arm lengths
    if "left_upper_arm_px" in distances_px and "right_upper_arm_px" in distances_px:
        distances_px["avg_upper_arm_px"] = (
            distances_px["left_upper_arm_px"] + distances_px["right_upper_arm_px"]
        ) / 2.0
    if "left_forearm_px" in distances_px and "right_forearm_px" in distances_px:
        distances_px["avg_forearm_px"] = (
            distances_px["left_forearm_px"] + distances_px["right_forearm_px"]
        ) / 2.0

    # Total arm span / total arm length
    if "avg_upper_arm_px" in distances_px and "avg_forearm_px" in distances_px:
        distances_px["avg_arm_length_px"] = (
            distances_px["avg_upper_arm_px"] + distances_px["avg_forearm_px"]
        )

    # Approximate visual body height (nose to mid-ankle)
    if nose and la and ra:
        mid_ankle = ((la[0] + ra[0]) / 2.0, (la[1] + ra[1]) / 2.0)
        # Adding estimated top-of-head buffer (+15% of nose-to-shoulder)
        head_offset = 0.0
        if ls and rs:
            mid_shoulder = ((ls[0] + rs[0]) / 2.0, (ls[1] + rs[1]) / 2.0)
            head_offset = calculate_euclidean_distance(nose, mid_shoulder) * 0.65
        distances_px["visible_height_px"] = (
            calculate_euclidean_distance(nose, mid_ankle) + head_offset
        )

    return distances_px


def compute_body_proportions(
    named_landmarks: Dict[str, Dict[str, Any]]
) -> Dict[str, float]:
    """
    Computes scale-invariant body proportions and ratios (independent of image resolution).
    Uses torso length or shoulder width as reference baseline.
    """
    distances_px = compute_pixel_distances(named_landmarks)
    proportions: Dict[str, float] = {}

    torso_ref = distances_px.get("torso_length_px")
    shoulder_ref = distances_px.get("shoulder_width_px")

    if torso_ref and torso_ref > 0:
        if shoulder_ref:
            proportions["shoulder_to_torso_ratio"] = shoulder_ref / torso_ref
        if "hip_width_px" in distances_px:
            proportions["hip_to_torso_ratio"] = distances_px["hip_width_px"] / torso_ref
        if "avg_arm_length_px" in distances_px:
            proportions["arm_to_torso_ratio"] = distances_px["avg_arm_length_px"] / torso_ref

    if shoulder_ref and shoulder_ref > 0:
        if "hip_width_px" in distances_px:
            proportions["shoulder_to_hip_ratio"] = shoulder_ref / distances_px["hip_width_px"]
        if "avg_upper_arm_px" in distances_px:
            proportions["upper_arm_to_shoulder_ratio"] = distances_px["avg_upper_arm_px"] / shoulder_ref

    # Include raw pixel metrics cleanly inside dict
    proportions.update(distances_px)
    return proportions
