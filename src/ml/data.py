from pathlib import Path

import kagglehub
import pandas as pd

DATASETS_DIR = Path(__file__).resolve().parents[2] / "datasets"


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
