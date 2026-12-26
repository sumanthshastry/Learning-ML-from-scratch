from ml.data import DATASETS_DIR, MODELS_DIR, download_dataset, load_csv, load_model, save_model
from ml.plots import plot_kde_comparison, plot_scatter_comparison
from ml.preprocessing import compare_stats, scale, split_features_target

__all__ = [
    "DATASETS_DIR",
    "MODELS_DIR",
    "compare_stats",
    "download_dataset",
    "load_csv",
    "load_model",
    "plot_kde_comparison",
    "plot_scatter_comparison",
    "save_model",
    "scale",
    "split_features_target",
]


def main() -> None:
    print("Hello from ml!")
