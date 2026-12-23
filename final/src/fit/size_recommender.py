"""
size_recommender.py
-------------------
Compares S vs M size chart measurements against user's estimated body measurements.
Outputs:
  1. Recommended size: 'S' or 'M'
  2. Predicted fit for selected size: 'TIGHT', 'REGULAR', or 'LOOSE'
  3. Side-by-side comparison table and transparent decision rationale.
"""

from typing import Dict, Optional, Any, List
from ..garments.garment_metadata import GarmentItem, GarmentSizeChart
from .fit_rules import FitRuleEngine, FitClassification


class SizeRecommender:
    """
    Evaluates garment sizing options and determines optimal size (S vs M) for the user.
    """

    def __init__(self, rule_engine: Optional[FitRuleEngine] = None):
        self.rules = rule_engine or FitRuleEngine()

    def recommend(
        self,
        garment: GarmentItem,
        body_measurements: Dict[str, float],
        user_fit_preference: str = "REGULAR",  # 'TIGHT', 'REGULAR', or 'LOOSE'
    ) -> Dict[str, Any]:
        """
        Evaluates both S and M size options for the given garment and recommends the best fit.
        """
        evaluations: Dict[str, Dict[str, Any]] = {}
        candidate_sizes = ["S", "M"]

        for sz in candidate_sizes:
            chart = garment.get_size(sz)
            if chart:
                g_dict = {
                    "chest_cm": chart.chest_cm,
                    "shoulder_cm": chart.shoulder_cm,
                    "waist_cm": chart.waist_cm,
                    "length_cm": chart.length_cm,
                }
                fit_res = self.rules.evaluate_fit(body_measurements, g_dict)
                evaluations[sz] = {
                    "available": True,
                    "measurements_cm": g_dict,
                    "fit_label": fit_res.fit_label,
                    "chest_ease_cm": fit_res.chest_ease_cm,
                    "overall_score": fit_res.overall_score,
                    "reasoning": fit_res.reasoning,
                }
            else:
                evaluations[sz] = {
                    "available": False,
                    "fit_label": "UNKNOWN",
                    "overall_score": 0.0,
                    "reasoning": f"Size {sz} not listed in garment size chart.",
                }

        # Decision Strategy:
        # 1. Prefer size matching user's preferred fit (default: REGULAR)
        # 2. If one size is REGULAR, recommend it.
        # 3. If S is TIGHT and M is REGULAR -> choose M.
        # 4. If S is REGULAR and M is LOOSE -> choose S.
        # 5. If both are outside REGULAR, choose highest overall score.
        recommended_sz = "M"
        highest_score = -1.0
        decision_reasoning = ""

        score_s = evaluations.get("S", {}).get("overall_score", 0.0)
        score_m = evaluations.get("M", {}).get("overall_score", 0.0)
        label_s = evaluations.get("S", {}).get("fit_label")
        label_m = evaluations.get("M", {}).get("fit_label")

        if label_s == "REGULAR" and label_m != "REGULAR":
            recommended_sz = "S"
            decision_reasoning = "Size S offers standard regular wearing ease; Size M would be overly loose."
        elif label_m == "REGULAR" and label_s != "REGULAR":
            recommended_sz = "M"
            decision_reasoning = "Size M offers ideal regular wearing ease; Size S would feel tight across chest."
        elif label_s == "REGULAR" and label_m == "REGULAR":
            # Both regular, pick one with highest ease score
            if score_s >= score_m:
                recommended_sz = "S"
                decision_reasoning = "Both S and M fit comfortably; S provides a slightly sharper tailored silhouette."
            else:
                recommended_sz = "M"
                decision_reasoning = "Both S and M fit comfortably; M provides slightly more relaxed arm/chest ease."
        elif label_s == "TIGHT" and label_m == "LOOSE":
            # In-between: choose M for comfort or S for slim look
            if user_fit_preference == "TIGHT":
                recommended_sz = "S"
                decision_reasoning = "User prefers snug fit; selected S over loose M."
            else:
                recommended_sz = "M"
                decision_reasoning = "Size S is tight (<4cm ease); recommended M for wearable comfort and movement."
        else:
            recommended_sz = "M" if score_m >= score_s else "S"
            decision_reasoning = f"Recommended Size {recommended_sz} based on maximum anatomical ease compatibility."

        selected_eval = evaluations.get(recommended_sz, {})

        return {
            "product_id": garment.product_id,
            "brand": garment.brand,
            "title": garment.title,
            "recommended_size": recommended_sz,
            "predicted_fit": selected_eval.get("fit_label", "REGULAR"),
            "decision_reasoning": decision_reasoning,
            "size_evaluations": evaluations,
            "user_body_summary": {
                "chest_cm": body_measurements.get("chest_cm"),
                "waist_cm": body_measurements.get("waist_cm"),
                "shoulder_cm": body_measurements.get("shoulder_cm"),
            },
        }
