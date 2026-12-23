"""
garment_metadata.py
-------------------
Data models and canonical schemas for Men's Shirts garments and size measurements.
Units: Strictly centimetres (cm). Missing measurements are explicitly None / np.nan.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any


@dataclass
class GarmentSizeChart:
    """
    Physical measurements for a specific garment size (e.g. S or M).
    All measurements are GARMENT dimensions in centimetres (cm).
    """
    size_label: str  # 'S', 'M', etc.
    chest_cm: Optional[float] = None
    shoulder_cm: Optional[float] = None
    length_cm: Optional[float] = None
    sleeve_cm: Optional[float] = None
    waist_cm: Optional[float] = None
    fit_type: str = "Regular Fit"  # 'Slim Fit', 'Regular Fit', 'Relaxed Fit'


@dataclass
class GarmentItem:
    """
    Complete garment product metadata, catalog details, and multi-size charts.
    """
    product_id: str
    brand: str
    title: str
    gender: str = "Men"
    category: str = "Shirts"
    price: Optional[float] = None
    original_price: Optional[float] = None
    discount: Optional[str] = None
    fabric: Optional[str] = None
    fit: Optional[str] = None
    pattern: Optional[str] = None
    sleeve: Optional[str] = None
    rating: Optional[float] = None
    review_count: Optional[float] = None
    product_url: Optional[str] = None
    image_url: Optional[str] = None
    local_image_path: Optional[str] = None
    available_sizes: List[str] = field(default_factory=list)
    size_charts: Dict[str, GarmentSizeChart] = field(default_factory=dict)

    def get_size(self, size_label: str) -> Optional[GarmentSizeChart]:
        """Returns size chart for S, M, etc."""
        return self.size_charts.get(size_label.upper())
