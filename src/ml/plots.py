import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns
from IPython.display import display

from ml.preprocessing import COMMON_TRANSFORMS, DISCRETIZE_STRATEGIES, bin_labels, discretize, to_transformer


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


def plot_discretization(
    x: pd.DataFrame,
    strategy: str = "quantile",
    n_bins: int | dict[str, int] = 10,
    columns: list[str] | None = None,
    sample_size: int = 5,
    random_state: int | None = None,
) -> None:
    """One row per column: before (histogram + bin edges) and after (rows per bin), side by side.

    Also shows ``sample_size`` random rows (value, bin number and interval label per column).
    """
    columns = list(columns if columns is not None else x.columns)
    binned, _, kbins = discretize(x, n_bins=n_bins, strategy=strategy, columns=columns)
    fig, axes = plt.subplots(len(columns), 2, figsize=(12, 4 * len(columns)), squeeze=False)
    for row, column in enumerate(columns):
        before, after = axes[row]
        before.hist(x[column], bins=30, color="steelblue")
        for edge in kbins.bin_edges_[row]:
            before.axvline(edge, color="red", linewidth=0.8)
        before.set_title(f"{column} - before")

        counts = binned[column].astype(int).value_counts().sort_index()
        after.bar(counts.index, counts.values, color="indianred")
        after.set_xlabel("bin number")
        after.set_title(f"{column} - after ({strategy}, {kbins.n_bins_[row]} bins)")
    plt.tight_layout()
    plt.show()

    result = pd.DataFrame(index=x.index)
    for row, column in enumerate(columns):
        result[column] = x[column]
        result[f"{column}_bin"] = binned[column]
        result[f"{column}_label"] = bin_labels(x[column], kbins, row)
    if sample_size:
        display(result.sample(min(sample_size, len(result)), random_state=random_state))


def plot_overlay_comparison(
    full: pd.DataFrame,
    reduced: pd.DataFrame,
    columns: list[str],
    labels: tuple[str, str] = ("Full dataset", "After CCA"),
    bins: int = 50,
    figsize: tuple[float, float] = (14, 4),
) -> None:
    """For each of the given numerical ``columns``, overlay ``full`` and ``reduced`` as histograms and as
    density curves. If the two curves match, the rows removed from ``full`` were a random sample of it
    (missing completely at random).
    """
    colors = ("red", "green")
    for column in columns:
        fig, (ax_hist, ax_pdf) = plt.subplots(ncols=2, figsize=figsize)
        for data, label, color, alpha in zip((full, reduced), labels, colors, (1.0, 0.8)):
            data[column].hist(bins=bins, ax=ax_hist, density=True, color=color, alpha=alpha, label=label)
            data[column].plot.density(ax=ax_pdf, color=color, label=label)
        ax_hist.set_title(f"{column}: histogram")
        ax_pdf.set_title(f"{column}: density")
        ax_hist.legend()
        ax_pdf.legend()
        fig.tight_layout()
        plt.show()


def plot_imputation_comparison(
    original: pd.Series,
    variants: pd.DataFrame,
    kind: str = "kde",
    figsize: tuple[float, float] = (8, 5),
) -> None:
    """Plot a column with missing values next to its imputed variants (``impute_variants``).

    ``kind="kde"`` overlays the density curves; ``kind="box"`` draws one box plot per version.
    """
    data = pd.concat([original, variants.add_prefix(f"{original.name}_")], axis=1)
    fig, ax = plt.subplots(figsize=figsize)
    if kind == "kde":
        data.plot(kind="kde", ax=ax)
    elif kind == "box":
        data.boxplot(ax=ax)
    else:
        raise ValueError(f"kind must be 'kde' or 'box', got {kind!r}")
    ax.set_title(f"{original.name}: original vs imputed")
    if kind == "kde":
        ax.legend(loc="best")
    plt.show()


def plot_before_after(before: pd.DataFrame, after: pd.DataFrame, column: str) -> None:
    """Histogram and box plot of one column, before (top row) and after (bottom row).

    Used to check an outlier treatment such as trimming or capping.
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 8))

    sns.histplot(before[column], kde=True, ax=axes[0, 0])
    sns.boxplot(x=before[column], ax=axes[0, 1])
    axes[0, 0].set_title(f"{column}: before")

    sns.histplot(after[column], kde=True, ax=axes[1, 0])
    sns.boxplot(x=after[column], ax=axes[1, 1])
    axes[1, 0].set_title(f"{column}: after")

    plt.tight_layout()
    plt.show()
