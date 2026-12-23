"""
fit_rules.py
------------
Transparent, rule-based garment ease calculations and fit compatibility prediction.
Labels:
  - TIGHT (Ease < 4 cm)
  - REGULAR (4 cm <= Ease <= 10 cm)
  - LOOSE (Ease > 10 cm)
"""

from dataclasses import dataclass, field
from typing import Dict, Optional, Any, Tuple


@dataclass
class FitClassification:
    """
    Detailed fit result for a specific garment size compared against body measurements.
    """
    fit_label: str  # 'TIGHT', 'REGULAR', or 'LOOSE'
    chest_ease_cm: Optional[float] = None
    waist_ease_cm: Optional[float] = None
    shoulder_ease_cm: Optional[float] = None
    overall_score: float = 0.0  # 0.0 to 1.0 (1.0 = optimal regular ease ~ 6-8 cm)
    reasoning: str = ""


class FitRuleEngine:
    """
    Standard tailoring ease rules for Men's Shirts.
    Garment measurements must exceed body measurements for wearing ease and movement.
    """

    # Wearing ease thresholds for Men's Shirts (in cm)
    # Wearing ease = Garment Measurement - Body Measurement
    TIGHT_THRESHOLD_CM = 4.0     # Under 4 cm ease is restrictive/tight
    LOOSE_THRESHOLD_CM = 10.0    # Above 10 cm ease is baggy/loose
    OPTIMAL_EASE_CM = 7.0        # 6 to 8 cm is standard tailored regular fit

    @classmethod
    def evaluate_fit(
        cls,
        body_measurements: Dict[str, float],
        garment_measurements: Dict[str, float],
    ) -> FitClassification:
        """
        Compares body vs garment measurements and predicts TIGHT, REGULAR, or LOOSE.
        """
        b_chest = body_measurements.get("chest_cm") or body_measurements.get("chest")
        b_waist = body_measurements.get("waist_cm") or body_measurements.get("waist")
        b_shoulder = body_measurements.get("shoulder_cm") or body_measurements.get("shoulder")

        g_chest = garment_measurements.get("chest_cm")
        g_waist = garment_measurements.get("waist_cm")
        g_shoulder = garment_measurements.get("shoulder_cm")

        chest_ease = round(g_chest - b_chest, 1) if (g_chest and b_chest) else None
        waist_ease = round(g_waist - b_waist, 1) if (g_waist and b_waist) else None
        shoulder_ease = round(g_shoulder - b_shoulder, 1) if (g_shoulder and b_shoulder) else None

        # Primary determinant for Men's Shirts is Chest ease
        primary_ease = chest_ease
        if primary_ease is None and waist_ease is not None:
            primary_ease = waist_ease

        if primary_ease is None:
            return FitClassification(
                fit_label="REGULAR",
                reasoning="Insufficient garment dimension data; defaulted to standard regular.",
            )

        # Classification rules
        reasons = []
        if primary_ease < cls.TIGHT_THRESHOLD_CM:
            label = "TIGHT"
            reasons.append(
                f"Chest ease is {primary_ease:+.1f} cm (< {cls.TIGHT_THRESHOLD_CM} cm threshold). "
                f"Garment will feel snug with tension across buttons."
            )
        elif primary_ease > cls.LOOSE_THRESHOLD_CM:
            label = "LOOSE"
            reasons.append(
                f"Chest ease is {primary_ease:+.1f} cm (> {cls.LOOSE_THRESHOLD_CM} cm threshold). "
                f"Garment will have generous extra room/relaxed drape."
            )
        else:
            label = "REGULAR"
            reasons.append(
                f"Chest ease is {primary_ease:+.1f} cm (comfortably within {cls.TIGHT_THRESHOLD_CM} - {cls.LOOSE_THRESHOLD_CM} cm range). "
                f"Ideal balance of mobility and tailored silhouette."
            )

        # Check shoulder ease for secondary warning
        if shoulder_ease is not None:
            if shoulder_ease < 0:
                reasons.append(f"Note: Shoulder seam is {shoulder_ease:+.1f} cm narrower than body.")
            elif shoulder_ease > 5:
                reasons.append(f"Note: Shoulder seam drops {shoulder_ease:+.1f} cm past natural shoulder.")

        # Compute suitability score (peaks at optimal ease)
        dist_from_opt = abs(primary_ease - cls.OPTIMAL_EASE_CM)
        score = max(0.0, min(1.0, 1.0 - (dist_from_opt / 12.0)))

        return FitClassification(
            fit_label=label,
            chest_ease_cm=chest_ease,
            waist_ease_cm=waist_ease,
            shoulder_ease_cm=shoulder_ease,
            overall_score=round(score, 2),
            reasoning=" ".join(reasons),
        )
