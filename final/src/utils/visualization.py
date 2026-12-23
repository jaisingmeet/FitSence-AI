"""
visualization.py
----------------
Visualization utilities for pose landmarks, body measurements,
garment overlays, and fit badges.
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Any, Optional

# Standard 33 MediaPipe pose landmark connections
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12),  # Shoulders
    (11, 13), (13, 15),  # Left arm
    (15, 17), (15, 19), (15, 21),
    (12, 14), (14, 16),  # Right arm
    (16, 18), (16, 20), (16, 22),
    (11, 23), (12, 24),  # Torso
    (23, 24),  # Hips
    (23, 25), (25, 27), (27, 29), (29, 31),  # Left leg
    (24, 26), (26, 28), (28, 30), (30, 32),  # Right leg
]

# Color Palette (BGR)
COLOR_GREEN = (0, 220, 100)
COLOR_CYAN = (255, 200, 0)
COLOR_WHITE = (255, 255, 255)
COLOR_BLUE = (255, 140, 0)
COLOR_ORANGE = (0, 140, 255)
COLOR_RED = (50, 50, 240)
COLOR_BG_DARK = (30, 30, 30)


def draw_pose_landmarks(
    frame: np.ndarray,
    landmarks: Any,
    point_color: Tuple[int, int, int] = COLOR_GREEN,
    connection_color: Tuple[int, int, int] = COLOR_WHITE,
    radius: int = 4,
    thickness: int = 2,
) -> np.ndarray:
    """
    Draws pose landmarks and skeletal connections on an OpenCV image frame.
    """
    out = frame.copy()
    h, w, _ = out.shape

    points = []
    for lm in landmarks:
        x = int(lm.x * w)
        y = int(lm.y * h)
        points.append((x, y))

    # Draw connection lines
    for start, end in POSE_CONNECTIONS:
        if start < len(points) and end < len(points):
            p1, p2 = points[start], points[end]
            # Verify coordinates are inside frame boundaries
            if 0 <= p1[0] < w and 0 <= p1[1] < h and 0 <= p2[0] < w and 0 <= p2[1] < h:
                cv2.line(out, p1, p2, connection_color, thickness)

    # Draw landmark keypoints
    for x, y in points:
        if 0 <= x < w and 0 <= y < h:
            cv2.circle(out, (x, y), radius, point_color, -1)
            cv2.circle(out, (x, y), radius + 1, (0, 0, 0), 1)

    return out


def draw_measurement_annotations(
    frame: np.ndarray,
    pixel_coords: Dict[str, Tuple[int, int]],
    proportions_or_cm: Dict[str, float],
    unit: str = "cm",
) -> np.ndarray:
    """
    Draws specific measurement lines (shoulders, torso, hips) with numerical text overlays.
    """
    out = frame.copy()

    # Draw shoulder line
    if "left_shoulder" in pixel_coords and "right_shoulder" in pixel_coords:
        p1 = pixel_coords["left_shoulder"]
        p2 = pixel_coords["right_shoulder"]
        val = proportions_or_cm.get("shoulder_width", 0.0)
        cv2.line(out, p1, p2, COLOR_CYAN, 3)
        mid_x = (p1[0] + p2[0]) // 2
        mid_y = (p1[1] + p2[1]) // 2 - 10
        cv2.putText(
            out, f"Shoulder: {val:.1f} {unit}", (mid_x - 60, mid_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_CYAN, 2
        )

    # Draw hip line
    if "left_hip" in pixel_coords and "right_hip" in pixel_coords:
        p1 = pixel_coords["left_hip"]
        p2 = pixel_coords["right_hip"]
        val = proportions_or_cm.get("hip_width", 0.0)
        cv2.line(out, p1, p2, COLOR_ORANGE, 3)
        mid_x = (p1[0] + p2[0]) // 2
        mid_y = (p1[1] + p2[1]) // 2 + 20
        cv2.putText(
            out, f"Hip: {val:.1f} {unit}", (mid_x - 40, mid_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_ORANGE, 2
        )

    # Draw torso line (mid-shoulder to mid-hip)
    if (
        "left_shoulder" in pixel_coords and "right_shoulder" in pixel_coords
        and "left_hip" in pixel_coords and "right_hip" in pixel_coords
    ):
        ms = (
            (pixel_coords["left_shoulder"][0] + pixel_coords["right_shoulder"][0]) // 2,
            (pixel_coords["left_shoulder"][1] + pixel_coords["right_shoulder"][1]) // 2,
        )
        mh = (
            (pixel_coords["left_hip"][0] + pixel_coords["right_hip"][0]) // 2,
            (pixel_coords["left_hip"][1] + pixel_coords["right_hip"][1]) // 2,
        )
        val = proportions_or_cm.get("torso_length", 0.0)
        cv2.line(out, ms, mh, (200, 100, 255), 2)
        mid_y = (ms[1] + mh[1]) // 2
        cv2.putText(
            out, f"Torso: {val:.1f} {unit}", (ms[0] + 10, mid_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 100, 255), 2
        )

    return out


def draw_fit_badge(
    frame: np.ndarray,
    fit_label: str,
    recommended_size: str,
    garment_title: Optional[str] = None,
    position: Tuple[int, int] = (20, 40),
) -> np.ndarray:
    """
    Renders a semi-transparent HUD card with Fit Prediction and Size Recommendation.
    """
    out = frame.copy()
    x, y = position

    # Determine badge color based on fit label
    label_upper = fit_label.upper()
    if label_upper == "REGULAR":
        badge_color = COLOR_GREEN
    elif label_upper == "TIGHT":
        badge_color = COLOR_ORANGE
    else:  # LOOSE
        badge_color = COLOR_BLUE

    # Draw background box
    box_w, box_h = 320, 120
    overlay = out.copy()
    cv2.rectangle(overlay, (x, y), (x + box_w, y + box_h), COLOR_BG_DARK, -1)
    cv2.rectangle(overlay, (x, y), (x + box_w, y + box_h), badge_color, 2)
    cv2.addWeighted(overlay, 0.85, out, 0.15, 0, out)

    # Texts
    cv2.putText(
        out, f"FIT PREDICTION: {label_upper}",
        (x + 15, y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, badge_color, 2
    )
    cv2.putText(
        out, f"RECOMMENDED SIZE: {recommended_size.upper()}",
        (x + 15, y + 65), cv2.FONT_HERSHEY_SIMPLEX, 0.75, COLOR_WHITE, 2
    )
    if garment_title:
        short_title = garment_title[:32] + "..." if len(garment_title) > 35 else garment_title
        cv2.putText(
            out, short_title,
            (x + 15, y + 98), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1
        )

    return out


def create_side_by_side_display(
    img_left: np.ndarray,
    img_right: np.ndarray,
    left_title: str = "Input / Tracking",
    right_title: str = "Try-On / Fit Result",
) -> np.ndarray:
    """
    Combines two images horizontally with titles, matching heights.
    """
    h1, w1 = img_left.shape[:2]
    h2, w2 = img_right.shape[:2]

    target_h = max(h1, h2, 480)
    resized_left = cv2.resize(img_left, (int(w1 * (target_h / h1)), target_h))
    resized_right = cv2.resize(img_right, (int(w2 * (target_h / h2)), target_h))

    combined = np.hstack([resized_left, resized_right])

    # Add header bars
    cv2.putText(
        combined, left_title, (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
    )
    cv2.putText(
        combined, right_title, (resized_left.shape[1] + 20, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
    )

    return combined
