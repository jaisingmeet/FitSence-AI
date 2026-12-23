"""
calibration.py
--------------
Converts proportional pixel distances to calibrated physical measurements (cm)
using optional user height, calibration anchors, or manual override values.
Strictly separates:
  - 'estimated_*_cm' (vision/algorithm derived)
  - 'manual_*_cm' (direct user input)
"""

from dataclasses import dataclass, field
from typing import Dict, Optional, Any


@dataclass
class UserProfile:
    """
    User-provided demographic and manual measurements.
    """
    height_cm: Optional[float] = None
    weight_kg: Optional[float] = None
    gender: str = "male"  # Default focused on Men's clothing
    manual_chest_cm: Optional[float] = None
    manual_waist_cm: Optional[float] = None
    manual_shoulder_cm: Optional[float] = None


class BodyCalibrator:
    """
    Translates raw pixel distances and body proportions into real-world centimetres.
    """

    # Anthropometric standard adult male reference ratios (based on ISO / BodyM standards)
    # Typical adult male proportions:
    # - Height is ~7.5 to 8 heads
    # - Torso length is ~28-30% of total height
    # - Biacromial shoulder breadth is ~22-25% of total height
    # - Total arm length is ~43-45% of total height
    DEFAULT_MALE_HEIGHT_CM = 175.0

    def __init__(self, user_profile: Optional[UserProfile] = None):
        self.profile = user_profile or UserProfile()

    def calibrate(
        self,
        proportions: Dict[str, float],
        full_body_visible: bool = True,
    ) -> Dict[str, Any]:
        """
        Calculates physical real-world measurements in centimetres.
        Returns a dictionary with clearly distinguished estimated and manual values.
        """
        results: Dict[str, Any] = {
            "calibration_source": "height_ratio",
            "is_calibrated": False,
            "height_cm": self.profile.height_cm or self.DEFAULT_MALE_HEIGHT_CM,
            "weight_kg": self.profile.weight_kg,
            "estimated": {},
            "manual": {},
            "final_used": {},
        }

        user_h_cm = results["height_cm"]
        cm_per_pixel = None

        # Strategy 1: If full body is visible and height in pixels is measurable
        vis_height_px = proportions.get("visible_height_px")
        if full_body_visible and vis_height_px and vis_height_px > 100:
            cm_per_pixel = user_h_cm / vis_height_px
            results["calibration_source"] = "full_body_scale"
            results["is_calibrated"] = True

        # Strategy 2: If only upper body is in camera frame, use torso ratio
        elif "torso_length_px" in proportions and proportions["torso_length_px"] > 50:
            # Torso length (mid-shoulder to mid-hip) in adult men is approx 29% of standing height
            expected_torso_cm = user_h_cm * 0.29
            cm_per_pixel = expected_torso_cm / proportions["torso_length_px"]
            results["calibration_source"] = "torso_proportional_scale"
            results["is_calibrated"] = True

        # Compute estimated linear distances in cm
        if cm_per_pixel is not None:
            if "shoulder_width_px" in proportions:
                results["estimated"]["shoulder_breadth_cm"] = round(
                    proportions["shoulder_width_px"] * cm_per_pixel, 1
                )
            if "torso_length_px" in proportions:
                results["estimated"]["torso_length_cm"] = round(
                    proportions["torso_length_px"] * cm_per_pixel, 1
                )
            if "hip_width_px" in proportions:
                results["estimated"]["hip_breadth_cm"] = round(
                    proportions["hip_width_px"] * cm_per_pixel, 1
                )
            if "avg_arm_length_px" in proportions:
                results["estimated"]["arm_length_cm"] = round(
                    proportions["avg_arm_length_px"] * cm_per_pixel, 1
                )

            # Anthropometric circumference estimation (breadth-to-circumference approximation)
            # Frontal shoulder breadth ~ 38-46 cm; Chest circumference ~ 2.4 - 2.55 * shoulder breadth (elliptical torso)
            sb = results["estimated"].get("shoulder_breadth_cm")
            if sb:
                # Elliptical circumference approximation for chest
                results["estimated"]["chest_circumference_cm"] = round(sb * 2.45, 1)

            hb = results["estimated"].get("hip_breadth_cm")
            if hb:
                results["estimated"]["waist_circumference_cm"] = round(hb * 2.65, 1)

        # Record manual overrides if provided by user
        if self.profile.manual_chest_cm is not None:
            results["manual"]["chest_circumference_cm"] = self.profile.manual_chest_cm
        if self.profile.manual_waist_cm is not None:
            results["manual"]["waist_circumference_cm"] = self.profile.manual_waist_cm
        if self.profile.manual_shoulder_cm is not None:
            results["manual"]["shoulder_breadth_cm"] = self.profile.manual_shoulder_cm

        # Compile final used values (prioritize manual override over estimated)
        results["final_used"]["chest_cm"] = (
            results["manual"].get("chest_circumference_cm")
            or results["estimated"].get("chest_circumference_cm", 96.0)
        )
        results["final_used"]["waist_cm"] = (
            results["manual"].get("waist_circumference_cm")
            or results["estimated"].get("waist_circumference_cm", 84.0)
        )
        results["final_used"]["shoulder_cm"] = (
            results["manual"].get("shoulder_breadth_cm")
            or results["estimated"].get("shoulder_breadth_cm", 43.0)
        )
        results["final_used"]["arm_length_cm"] = (
            results["estimated"].get("arm_length_cm", 60.0)
        )

        return results
