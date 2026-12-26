import pickle
from pathlib import Path
from typing import Any

import kagglehub
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
DATASETS_DIR = ROOT_DIR / "datasets"
MODELS_DIR = ROOT_DIR / "models"


def download_dataset(handle: str, name: str) -> Path:
    """Download a Kaggle dataset into ``datasets/<name>``, skipping if it's already there."""
    output_dir = DATASETS_DIR / name
    if output_dir.exists() and any(output_dir.iterdir()):
        print(f"Using existing dataset: {output_dir}")
        return output_dir

    path = kagglehub.dataset_download(handle, output_dir=str(output_dir))
    print(f"Downloaded {handle} to: {path}")
    return Path(path)


def load_csv(name: str, filename: str, **read_csv_kwargs) -> pd.DataFrame:
    """Read ``datasets/<name>/<filename>``; extra kwargs go to ``pd.read_csv``."""
    return pd.read_csv(DATASETS_DIR / name / filename, **read_csv_kwargs)


def save_model(obj: Any, lesson: str, name: str) -> Path:
    """Pickle ``obj`` to ``models/<lesson>/<name>.pkl`` and return the path."""
    path = MODELS_DIR / lesson / f"{name}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(obj, f)
    return path


def load_model(lesson: str, name: str) -> Any:
    """Load an object saved with ``save_model``."""
    with (MODELS_DIR / lesson / f"{name}.pkl").open("rb") as f:
        return pickle.load(f)
