"""
Utility functions, non-hardcoded path management, and visualization helpers.
"""

from .paths import (
    PROJECT_ROOT,
    MODELS_DIR,
    DATASETS_DIR,
    DATA_DIR,
    NOTEBOOKS_DIR,
    DOCS_DIR,
    APP_DIR,
    get_model_path,
    get_dataset_path,
    get_garment_dir,
    get_myntra_csv_path,
    get_fit_data_path,
)

from .visualization import (
    draw_pose_landmarks,
    draw_measurement_annotations,
    draw_fit_badge,
    create_side_by_side_display,
)

__all__ = [
    "PROJECT_ROOT",
    "MODELS_DIR",
    "DATASETS_DIR",
    "DATA_DIR",
    "NOTEBOOKS_DIR",
    "DOCS_DIR",
    "APP_DIR",
    "get_model_path",
    "get_dataset_path",
    "get_garment_dir",
    "get_myntra_csv_path",
    "get_fit_data_path",
    "draw_pose_landmarks",
    "draw_measurement_annotations",
    "draw_fit_badge",
    "create_side_by_side_display",
]
