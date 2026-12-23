"""
garment_loader.py
-----------------
Loads men's shirts catalog and size details from real collected CSV files.
Prioritizes real cleaned data in `data/garments/men_shirts_sm.csv` and
falls back to `data/myntra/shirts_details.csv`.
Zero fabricated numbers: missing fields remain strictly None/NaN.
"""

from pathlib import Path
from typing import List, Dict, Optional, Any
import pandas as pd
import numpy as np

from ..utils.paths import DATA_GARMENTS_DIR, get_myntra_csv_path
from .garment_metadata import GarmentItem, GarmentSizeChart
from .size_chart import SizeChartParser


class GarmentLoader:
    """
    Reads and indexes Men's Shirts from real Myntra collected CSV data.
    """

    def __init__(self, csv_path: Optional[Path] = None):
        # Prioritize standardized real dataset if available
        standard_sm = DATA_GARMENTS_DIR / "men_shirts_sm.csv"
        if csv_path is not None:
            self.csv_path = csv_path
        elif standard_sm.exists():
            self.csv_path = standard_sm
        else:
            self.csv_path = get_myntra_csv_path("shirts_details.csv")

        self.items: List[GarmentItem] = []
        self._load_catalog()

    def _load_catalog(self):
        """Loads and parses garments from CSV."""
        if not self.csv_path.exists():
            return

        try:
            df = pd.read_csv(self.csv_path, low_memory=False)
        except Exception:
            return

        # Format A: Standardized men_shirts_sm.csv
        if "chest_cm" in df.columns and "size" in df.columns:
            self._load_standard_sm_format(df)
        else:
            # Format B: Raw shirts_details.csv with sizeChartJson
            self._load_raw_shirts_format(df)

    def _load_standard_sm_format(self, df: pd.DataFrame):
        """Parses rows from data/garments/men_shirts_sm.csv."""
        # Group by product_id to aggregate sizes
        grouped = df.groupby("product_id")

        for pid, group in grouped:
            first = group.iloc[0]
            brand = str(first.get("brand") or "Generic").strip()
            title = str(first.get("title") or "Casual Shirt").strip()
            gender = str(first.get("gender") or "Men").strip()
            category = str(first.get("category") or "Shirts").strip()
            fit_type = str(first.get("fit") or "Regular Fit").strip()

            size_charts = {}
            avail_sizes = []

            for _, row in group.iterrows():
                sz = str(row.get("size") or "").strip().upper()
                if not sz:
                    continue
                avail_sizes.append(sz)

                def _safe_float(val):
                    return float(val) if pd.notna(val) else None

                chart = GarmentSizeChart(
                    size_label=sz,
                    chest_cm=_safe_float(row.get("chest_cm")),
                    shoulder_cm=_safe_float(row.get("shoulder_cm")),
                    length_cm=_safe_float(row.get("length_cm")),
                    sleeve_cm=_safe_float(row.get("sleeve_cm")),
                    waist_cm=_safe_float(row.get("waist_cm")),
                    fit_type=fit_type,
                )
                size_charts[sz] = chart

            item = GarmentItem(
                product_id=str(pid),
                brand=brand,
                title=title,
                gender=gender,
                category=category,
                price=float(first.get("price")) if pd.notna(first.get("price")) else None,
                fabric=str(first.get("fabric")) if pd.notna(first.get("fabric")) else None,
                fit=fit_type,
                pattern=str(first.get("pattern")) if pd.notna(first.get("pattern")) else None,
                sleeve=str(first.get("sleeve")) if pd.notna(first.get("sleeve")) else None,
                image_url=str(first.get("image_url")) if pd.notna(first.get("image_url")) else None,
                product_url=str(first.get("product_url")) if pd.notna(first.get("product_url")) else None,
                available_sizes=avail_sizes,
                size_charts=size_charts,
            )
            self.items.append(item)

    def _load_raw_shirts_format(self, df: pd.DataFrame):
        """Parses rows from data/raw/shirts_details.csv."""
        for _, row in df.iterrows():
            pid = str(row.get("productId") or row.get("product_id") or "").strip()
            if not pid:
                continue

            brand = str(row.get("brand") or "Generic").strip()
            title = str(row.get("title") or "Casual Shirt").strip()
            gender = str(row.get("gender") or "Men").strip()
            category = str(row.get("category") or "Shirts").strip()
            fit_type = str(row.get("fit") or "Regular Fit").strip()

            raw_sc = row.get("sizeChartJson")
            size_charts = SizeChartParser.parse_size_chart_json(raw_sc, fit_type=fit_type)

            avail_sizes_str = str(row.get("availableSizes") or "")
            avail_sizes = [s.strip().upper() for s in avail_sizes_str.replace('"', '').split(",") if s.strip()]

            raw_price = str(row.get("price") or "").replace("₹", "").replace(",", "").strip()
            try:
                price = float(raw_price)
            except Exception:
                price = None

            img_url = str(row.get("primaryImageUrl") or row.get("primary_image_url") or "")
            prod_url = str(row.get("productUrl") or row.get("product_url") or "")

            item = GarmentItem(
                product_id=pid,
                brand=brand,
                title=title,
                gender=gender,
                category=category,
                price=price,
                fabric=str(row.get("fabric") or "") if pd.notna(row.get("fabric")) else None,
                fit=fit_type,
                pattern=str(row.get("pattern") or "") if pd.notna(row.get("pattern")) else None,
                sleeve=str(row.get("sleeve") or "") if pd.notna(row.get("sleeve")) else None,
                image_url=img_url if img_url and img_url != "nan" else None,
                product_url=prod_url if prod_url and prod_url != "nan" else None,
                available_sizes=avail_sizes,
                size_charts=size_charts,
            )
            self.items.append(item)

    def get_items_with_sizes(self, required_sizes: List[str] = ["S", "M"]) -> List[GarmentItem]:
        """
        Returns list of garments that have size charts for the requested sizes (e.g. S and M).
        """
        matched = []
        for item in self.items:
            has_all = any(sz in item.size_charts for sz in required_sizes)
            if has_all:
                matched.append(item)
        return matched

    def get_item_by_id(self, product_id: str) -> Optional[GarmentItem]:
        """Looks up a garment by product ID."""
        for item in self.items:
            if str(item.product_id) == str(product_id):
                return item
        return None

    def to_dataframe(self, focus_sizes: List[str] = ["S", "M"]) -> pd.DataFrame:
        """
        Flattens catalog items and size charts into a clean analysis DataFrame.
        """
        records = []
        for item in self.items:
            for sz in focus_sizes:
                chart = item.get_size(sz)
                records.append({
                    "product_id": item.product_id,
                    "brand": item.brand,
                    "title": item.title,
                    "category": item.category,
                    "fit_type": item.fit,
                    "size": sz,
                    "chest_cm": chart.chest_cm if chart else None,
                    "shoulder_cm": chart.shoulder_cm if chart else None,
                    "length_cm": chart.length_cm if chart else None,
                    "sleeve_cm": chart.sleeve_cm if chart else None,
                    "waist_cm": chart.waist_cm if chart else None,
                    "price": item.price,
                    "image_url": item.image_url,
                })
        return pd.DataFrame(records)
