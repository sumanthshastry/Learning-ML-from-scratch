import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns

from ml.preprocessing import COMMON_TRANSFORMS, to_transformer


def plot_scatter_comparison(
    before: pd.DataFrame,
    after: pd.DataFrame,
    x: str,
    y: str,
    hue: pd.Series | None = None,
    titles: tuple[str, str] = ("Before Scaling", "After Scaling"),
) -> None:
    """Scatter ``x`` vs ``y`` before and after a transformation, side by side."""
    fig, axes = plt.subplots(ncols=2, figsize=(12, 5))
    for ax, data, title in zip(axes, (before, after), titles):
        sns.scatterplot(data=data, x=x, y=y, hue=hue, ax=ax)
        ax.set_title(title)
    plt.show()


def plot_kde_comparison(
    before: pd.DataFrame,
    after: pd.DataFrame,
    columns: list[str] | None = None,
    titles: tuple[str, str] = ("Before Scaling", "After Scaling"),
) -> None:
    """Overlay the distribution of each column before and after a transformation."""
    columns = columns or list(before.columns)
    fig, axes = plt.subplots(ncols=2, figsize=(12, 5))
    for ax, data, title in zip(axes, (before, after), titles):
        for column in columns:
            sns.kdeplot(data[column], ax=ax, label=column)
        ax.set_title(title)
        ax.legend()
    plt.show()


def plot_transform_scores(
    results: pd.DataFrame,
    metrics: tuple[str, ...] = ("test", "cv"),
    titles: dict[str, str] | None = None,
) -> None:
    """Bar charts of the table returned by ``compare_transforms``: one chart per metric,
    transforms along the x axis and one bar per model."""
    titles = titles or {"test": "Test accuracy", "cv": "Cross-validation accuracy"}
    fig, axes = plt.subplots(ncols=len(metrics), figsize=(6 * len(metrics), 4), squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        scores = results.xs(metric, axis=1, level=1)
        scores.plot.bar(ax=ax, rot=45)
        ax.set_title(titles.get(metric, metric))
        ax.set_xlabel("")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(max(0, scores.min().min() - 0.05), min(1, scores.max().max() + 0.05))
    fig.tight_layout()
    plt.show()


def plot_distribution_qq(
    x: pd.DataFrame,
    columns: list[str] | None = None,
    figsize: tuple[float, float] = (14, 4),
) -> None:
    """For each column, draw its histogram (with KDE) next to its Q-Q plot against a normal distribution."""
    for column in columns or list(x.columns):
        fig, (ax_hist, ax_qq) = plt.subplots(ncols=2, figsize=figsize)
        sns.histplot(x[column], kde=True, ax=ax_hist)
        ax_hist.set_title(column)
        stats.probplot(x[column].dropna().to_numpy(), plot=ax_qq)
        ax_qq.set_title(column)
        plt.show()


def plot_hist_comparison(
    before: pd.DataFrame,
    after: pd.DataFrame,
    columns: list[str] | None = None,
    titles: tuple[str, str] = ("before", "after"),
    figsize: tuple[float, float] = (14, 4),
) -> None:
    """For each column, draw its histogram (with KDE) before and after a transformation, side by side."""
    for column in columns or list(after.columns):
        fig, axes = plt.subplots(ncols=2, figsize=figsize)
        for ax, data, title in zip(axes, (before, after), titles):
            sns.histplot(data[column], kde=True, ax=ax)
            ax.set_title(f"{title} {column}")
        plt.show()


def plot_qq_comparison(
    x: pd.DataFrame,
    transforms: dict | None = None,
    columns: list[str] | None = None,
) -> None:
    """Q-Q plots of each column before and after each transform (one figure per transform).

    The closer the points sit to the red line, the closer the data is to a normal distribution.
    ``transforms`` has the same format as in ``compare_transforms`` and defaults to every
    entry of ``COMMON_TRANSFORMS`` except ``"none"``.
    """
    if transforms is None:
        transforms = {name: t for name, t in COMMON_TRANSFORMS.items() if t is not None}
    columns = columns or list(x.columns)

    for name, transform in transforms.items():
        transformed = np.asarray(to_transformer(transform).fit_transform(x[columns]))
        fig, axes = plt.subplots(nrows=len(columns), ncols=2, figsize=(12, 4 * len(columns)), squeeze=False)
        for row, column in enumerate(columns):
            stats.probplot(x[column].to_numpy(), plot=axes[row, 0])
            axes[row, 0].set_title(f"{column}: before {name}")
            stats.probplot(transformed[:, row], plot=axes[row, 1])
            axes[row, 1].set_title(f"{column}: after {name}")
        fig.tight_layout()
        plt.show()
