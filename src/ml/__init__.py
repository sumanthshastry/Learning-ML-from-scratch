from ml.data import DATASETS_DIR, download_dataset, load_csv
from ml.plots import plot_kde_comparison, plot_scatter_comparison
from ml.preprocessing import compare_stats, scale, split_features_target

__all__ = [
    "DATASETS_DIR",
    "compare_stats",
    "download_dataset",
    "load_csv",
    "plot_kde_comparison",
    "plot_scatter_comparison",
    "scale",
    "split_features_target",
]


def main() -> None:
    print("Hello from ml!")
