"""
size_chart.py
-------------
Parses raw scraped Myntra size charts, normalizes units from inches to centimetres,
and standardizes S and M sizing entries for Men's Shirts.
"""

import json
import re
from typing import Dict, List, Optional, Any
import numpy as np

from .garment_metadata import GarmentSizeChart

INCH_TO_CM = 2.54


class SizeChartParser:
    """
    Parses, validates, and normalizes garment size charts to centimetres.
    """

    @staticmethod
    def _parse_float(val: Any) -> Optional[float]:
        """Safely parses float from raw strings or numbers."""
        if val is None or pd_is_nan(val):
            return None
        if isinstance(val, (int, float)):
            return float(val) if not np.isnan(val) else None
        try:
            # Extract number from string like '38.0 in' or '42.5'
            clean = re.findall(r"[-+]?(?:\d*\.\d+|\d+)", str(val))
            if clean:
                return float(clean[0])
        except Exception:
            return None
        return None

    @classmethod
    def parse_size_chart_json(
        cls,
        raw_json_str: Any,
        fit_type: str = "Regular Fit",
    ) -> Dict[str, GarmentSizeChart]:
        """
        Parses JSON array stored in shirts_details.csv under 'sizeChartJson'.
        Converts inch measurements to cm.
        """
        results: Dict[str, GarmentSizeChart] = {}
        if not raw_json_str or pd_is_nan(raw_json_str):
            return results

        try:
            if isinstance(raw_json_str, str):
                rows = json.loads(raw_json_str)
            elif isinstance(raw_json_str, list):
                rows = raw_json_str
            else:
                return results
        except Exception:
            return results

        for row in rows:
            if not isinstance(row, dict):
                continue

            # Determine size label: 'S', 'M', '38', '40', etc.
            raw_label = str(row.get("Size") or row.get("col_0") or "").strip().upper()

            # Normalize size label
            normalized_label = None
            if raw_label in ("S", "38", "39"):
                normalized_label = "S"
            elif raw_label in ("M", "40", "41"):
                normalized_label = "M"
            elif raw_label in ("L", "42", "43"):
                normalized_label = "L"
            elif raw_label in ("XL", "44", "45"):
                normalized_label = "XL"
            else:
                normalized_label = raw_label

            # Extract fields in inches
            # Chest can appear as 'Chest (in)' or 'To Fit Chest (in)' or 'chest_in'
            chest_in = (
                cls._parse_float(row.get("Chest (in)"))
                or cls._parse_float(row.get("To Fit Chest (in)"))
                or cls._parse_float(row.get("chest_in"))
            )
            sh_in = (
                cls._parse_float(row.get("Across Shoulder (in)"))
                or cls._parse_float(row.get("Shoulder (in)"))
                or cls._parse_float(row.get("across_shoulder_in"))
            )
            len_in = (
                cls._parse_float(row.get("Front Length (in)"))
                or cls._parse_float(row.get("Length (in)"))
                or cls._parse_float(row.get("front_length_in"))
            )
            sleeve_in = (
                cls._parse_float(row.get("Sleeve Length (in)"))
                or cls._parse_float(row.get("sleeve_length_in"))
            )
            waist_in = (
                cls._parse_float(row.get("Waist (in)"))
                or cls._parse_float(row.get("waist_in"))
            )

            # Convert to cm (preserving None for missing values)
            chest_cm = round(chest_in * INCH_TO_CM, 1) if chest_in else None
            sh_cm = round(sh_in * INCH_TO_CM, 1) if sh_in else None
            len_cm = round(len_in * INCH_TO_CM, 1) if len_in else None
            sleeve_cm = round(sleeve_in * INCH_TO_CM, 1) if sleeve_in else None
            waist_cm = round(waist_in * INCH_TO_CM, 1) if waist_in else None

            chart = GarmentSizeChart(
                size_label=normalized_label,
                chest_cm=chest_cm,
                shoulder_cm=sh_cm,
                length_cm=len_cm,
                sleeve_cm=sleeve_cm,
                waist_cm=waist_cm,
                fit_type=fit_type,
            )

            # Store both specific code and normalized label if not yet present
            if normalized_label not in results:
                results[normalized_label] = chart

        return results


def pd_is_nan(val: Any) -> bool:
    """Helper to detect NaN without requiring pandas import here."""
    try:
        return np.isnan(val)
    except Exception:
        return False
