"""
paths.py
--------
Centralized, dynamic path configuration for Fashion AI / FitSense AI.
Uses pathlib.Path - strictly avoids hardcoded OS-specific paths.
"""

from pathlib import Path
import os

# Detect project root dynamically from this file: .../Fashion AI/src/utils/paths.py -> parents[2]
CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parents[2]

# Fallback check if run from a different working directory
if not (PROJECT_ROOT / "Datasets").exists() and not (PROJECT_ROOT / "Notebooks").exists():
    env_root = os.getenv("FASHION_AI_ROOT")
    if env_root and Path(env_root).exists():
        PROJECT_ROOT = Path(env_root).resolve()
    else:
        # Check current working directory or known relative path
        cwd = Path.cwd().resolve()
        if (cwd / "Fashion AI").exists():
            PROJECT_ROOT = cwd / "Fashion AI"
        elif (cwd / "Datasets").exists():
            PROJECT_ROOT = cwd

# Core Directories
DATASETS_DIR = PROJECT_ROOT / "Datasets"
if not DATASETS_DIR.exists() and (PROJECT_ROOT / "datasets").exists():
    DATASETS_DIR = PROJECT_ROOT / "datasets"

# Models directory: check Models / models
MODELS_DIR = PROJECT_ROOT / "Models"
if not MODELS_DIR.exists() and (PROJECT_ROOT / "models").exists():
    MODELS_DIR = PROJECT_ROOT / "models"

DATA_DIR = PROJECT_ROOT / "data"
NOTEBOOKS_DIR = PROJECT_ROOT / "Notebooks"
DOCS_DIR = PROJECT_ROOT / "docs"
APP_DIR = PROJECT_ROOT / "app"
SRC_DIR = PROJECT_ROOT / "src"

# Sub-directories inside data/
DATA_GARMENTS_DIR = DATA_DIR / "garments"
DATA_MYNTRA_DIR = DATA_DIR / "myntra"
DATA_FIT_DIR = DATA_DIR / "fit"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_CANONICAL_DIR = DATA_DIR / "canonical"

# Dataset Sub-directories
BODYM_DIR = DATASETS_DIR / "bodym"
DEEPFASHION2_DIR = DATASETS_DIR / "DeepFashion2"
if not DEEPFASHION2_DIR.exists() and (DATASETS_DIR / "deepfashion2").exists():
    DEEPFASHION2_DIR = DATASETS_DIR / "deepfashion2"

# VITON-HD directory resolver (handles both VITON-HD and existing VITION-HD folder)
VITON_HD_DIR = DATASETS_DIR / "VITON-HD"
if not VITON_HD_DIR.exists() and (DATASETS_DIR / "VITION-HD").exists():
    VITON_HD_DIR = DATASETS_DIR / "VITION-HD"

# Checkpoints inside VITON-HD (checks final/Models, Models, and Datasets)
_possible_ckpt_dirs = [
    PROJECT_ROOT / "Models" / "VITION-HD" / "checkpoints",
    PROJECT_ROOT / "Models" / "VITON-HD" / "checkpoints",
    PROJECT_ROOT.parent / "final" / "Models" / "VITION-HD" / "checkpoints",
    MODELS_DIR / "VITION-HD" / "checkpoints",
    MODELS_DIR / "VITON-HD" / "checkpoints",
    VITON_HD_DIR / "Pre-Traind model" / "checkpoints",
    VITON_HD_DIR / "checkpoints",
]
VITON_CHECKPOINTS_DIR = next((d for d in _possible_ckpt_dirs if d.exists()), _possible_ckpt_dirs[0])


def get_model_path(model_type: str = "full") -> Path:
    """
    Returns path to MediaPipe Pose Landmarker task model.
    model_type: 'full' (default, optimal for live camera) or 'heavy' (high precision comparison)
    """
    model_name = f"pose_landmarker_{model_type.lower()}.task"
    path = MODELS_DIR / model_name
    return path


def get_dataset_path(dataset_name: str) -> Path:
    """
    Returns path to a specific dataset: 'bodym', 'deepfashion2', or 'viton_hd'.
    """
    name = dataset_name.lower().replace("-", "_")
    if name == "bodym":
        return BODYM_DIR
    elif name in ("deepfashion2", "deepfashion_2"):
        return DEEPFASHION2_DIR
    elif name in ("viton_hd", "viton", "vition_hd"):
        return VITON_HD_DIR
    else:
        return DATASETS_DIR / dataset_name


def get_garment_dir(sub_type: str = "raw") -> Path:
    """
    Returns directory under data/garments/: 'raw', 'segmented', 'masks', or 'metadata'.
    """
    p = DATA_GARMENTS_DIR / sub_type
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_myntra_csv_path(filename: str = "shirts_details.csv") -> Path:
    """
    Returns path to a Myntra data CSV in data/myntra/ or fallback to data/raw/.
    """
    target = DATA_MYNTRA_DIR / filename
    if target.exists():
        return target
    # Fallback to data/raw/
    raw_target = DATA_RAW_DIR / filename
    if raw_target.exists():
        return raw_target
    return target


def get_fit_data_path() -> Path:
    """
    Returns path to data/fit/fit_training.csv.
    """
    return DATA_FIT_DIR / "fit_training.csv"


def ensure_directories():
    """
    Ensures that all project subdirectories exist.
    """
    for d in [
        DATA_GARMENTS_DIR / "raw",
        DATA_GARMENTS_DIR / "segmented",
        DATA_GARMENTS_DIR / "masks",
        DATA_GARMENTS_DIR / "metadata",
        DATA_MYNTRA_DIR / "images",
        DATA_FIT_DIR,
        MODELS_DIR / "body_measurement",
        APP_DIR / "templates",
        APP_DIR / "static" / "css",
        APP_DIR / "static" / "js",
        APP_DIR / "components",
        DOCS_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)
