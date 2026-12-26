import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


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
