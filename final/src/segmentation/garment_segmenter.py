"""
garment_segmenter.py
--------------------
Modular Garment Segmentation & Background Removal pipeline.
Produces:
  1. Standardized RGB garment image (512x384 or 1024x768 for VTON)
  2. Binary garment mask (0 = background, 255 = garment)
  3. RGBA cutout with transparent background
Supports YOLO segmentation, CV GrabCut for studio photos, and DeepFashion2 annotations.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple, Any, Union
import cv2
import numpy as np
from PIL import Image

from ..utils.paths import get_garment_dir


class GarmentSegmenter:
    """
    Handles garment segmentation and alpha mask creation for virtual try-on.
    """

    def __init__(self, method: str = "grabcut_studio"):
        """
        method: 'yolo' (requires ultralytics and weights) or 'grabcut_studio' (fast CV baseline)
        """
        self.method = method
        self.yolo_model = None

        if self.method == "yolo":
            self._init_yolo()

    def _init_yolo(self):
        try:
            from ultralytics import YOLO
            # Try to load yolo11n-seg or yolov8n-seg
            self.yolo_model = YOLO("yolov8n-seg.pt")
        except Exception as e:
            # Fall back to GrabCut CV method if ultralytics or weights unavailable
            self.method = "grabcut_studio"

    def segment_image(
        self,
        image_input: Union[str, Path, np.ndarray],
        target_size: Tuple[int, int] = (768, 1024),  # Width, Height (VITON-HD standard)
    ) -> Dict[str, np.ndarray]:
        """
        Segments garment and returns dictionary with:
          - 'garment_bgr': Resized original garment
          - 'mask': Single-channel binary mask (uint8, 0 or 255)
          - 'cutout_rgba': 4-channel image with transparent background
          - 'cutout_on_white': Garment centered on clean white canvas
        """
        if isinstance(image_input, (str, Path)):
            img = cv2.imread(str(image_input))
            if img is None:
                raise FileNotFoundError(f"Garment image not found at {image_input}")
        else:
            img = image_input.copy()

        # Resize to standard aspect
        resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)

        if self.method == "yolo" and self.yolo_model is not None:
            mask = self._segment_yolo(resized)
        else:
            mask = self._segment_studio_grabcut(resized)

        # Build RGBA cutout
        b, g, r = cv2.split(resized)
        cutout_rgba = cv2.merge([b, g, r, mask])

        # Garment on pure white background
        white_bg = np.full_like(resized, 255)
        mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) / 255.0
        cutout_on_white = (resized * mask_3ch + white_bg * (1.0 - mask_3ch)).astype(np.uint8)

        return {
            "garment_bgr": resized,
            "mask": mask,
            "cutout_rgba": cutout_rgba,
            "cutout_on_white": cutout_on_white,
        }

    def _segment_studio_grabcut(self, img_bgr: np.ndarray) -> np.ndarray:
        """
        Reliable GrabCut and color saliency mask for studio/e-commerce catalog photos
        (such as Myntra white/light background garment shots).
        """
        h, w, _ = img_bgr.shape
        mask = np.zeros((h, w), np.uint8)

        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)

        # Margin box around edges
        margin_x = int(w * 0.05)
        margin_y = int(h * 0.05)
        rect = (margin_x, margin_y, w - 2 * margin_x, h - 2 * margin_y)

        # Initial GrabCut
        try:
            cv2.grabCut(
                img_bgr,
                mask,
                rect,
                bgd_model,
                fgd_model,
                iterCount=3,
                mode=cv2.GC_INIT_WITH_RECT,
            )
            final_mask = np.where((mask == 2) | (mask == 0), 0, 255).astype("uint8")
        except Exception:
            # Fallback: simple luminance thresholding for white background
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            _, final_mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)

        # Morphological clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, kernel, iterations=1)

        return final_mask

    def _segment_yolo(self, img_bgr: np.ndarray) -> np.ndarray:
        """Segments garment using YOLO segmentation model."""
        results = self.yolo_model(img_bgr, verbose=False)
        h, w, _ = img_bgr.shape
        mask = np.zeros((h, w), dtype=np.uint8)

        if results and results[0].masks is not None:
            # Combine masks
            for m in results[0].masks.data:
                m_np = m.cpu().numpy()
                m_resized = cv2.resize(m_np, (w, h))
                mask = np.maximum(mask, (m_resized > 0.5).astype(np.uint8) * 255)
            return mask

        return self._segment_studio_grabcut(img_bgr)

    def save_results(
        self,
        segmented_dict: Dict[str, np.ndarray],
        item_id: str,
    ) -> Dict[str, Path]:
        """
        Saves segmented output images to data/garments/segmented/ and data/garments/masks/.
        """
        seg_dir = get_garment_dir("segmented")
        mask_dir = get_garment_dir("masks")

        mask_path = mask_dir / f"{item_id}_mask.png"
        cutout_path = seg_dir / f"{item_id}_cutout.png"
        white_path = seg_dir / f"{item_id}_on_white.jpg"

        cv2.imwrite(str(mask_path), segmented_dict["mask"])
        cv2.imwrite(str(cutout_path), segmented_dict["cutout_rgba"])
        cv2.imwrite(str(white_path), segmented_dict["cutout_on_white"])

        return {
            "mask_path": mask_path,
            "cutout_path": cutout_path,
            "white_path": white_path,
        }
