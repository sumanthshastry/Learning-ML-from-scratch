from ml.data import DATASETS_DIR, MODELS_DIR, download_dataset, load_csv, load_model, save_model
from ml.plots import (
    plot_distribution_qq,
    plot_hist_comparison,
    plot_kde_comparison,
    plot_qq_comparison,
    plot_scatter_comparison,
    plot_transform_scores,
)
from ml.preprocessing import COMMON_TRANSFORMS, compare_stats, compare_transforms, scale, split_features_target

__all__ = [
    "COMMON_TRANSFORMS",
    "DATASETS_DIR",
    "MODELS_DIR",
    "compare_stats",
    "compare_transforms",
    "download_dataset",
    "load_csv",
    "load_model",
    "plot_distribution_qq",
    "plot_hist_comparison",
    "plot_kde_comparison",
    "plot_qq_comparison",
    "plot_scatter_comparison",
    "plot_transform_scores",
    "save_model",
    "scale",
    "split_features_target",
]


def main() -> None:
    print("Hello from ml!")
