from typing import Any, Callable, overload

import numpy as np
import pandas as pd
from sklearn.base import TransformerMixin, clone
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, PowerTransformer


def _reciprocal(x):
    # +1 keeps zeros from dividing by zero
    return 1 / (x + 1)


# Name -> NumPy function, or an already-built transformer. ``None`` means "leave the data as is".
COMMON_TRANSFORMS: dict[str, Callable | TransformerMixin | None] = {
    "none": None,
    "log1p": np.log1p,
    "sqrt": np.sqrt,
    "cbrt": np.cbrt,
    "square": np.square,
    "reciprocal": _reciprocal,
    "yeo-johnson": PowerTransformer(method="yeo-johnson"),
}


def to_transformer(transform: Callable | TransformerMixin | None) -> TransformerMixin:
    """Turn a function, a transformer or ``None`` (no change) into an unfitted transformer."""
    if transform is None:
        return FunctionTransformer()
    if isinstance(transform, TransformerMixin):
        return clone(transform)
    return FunctionTransformer(func=transform)


def compare_transforms(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    models: dict[str, Any],
    transforms: dict[str, Callable | TransformerMixin | None] | None = None,
    cv: int = 10,
) -> pd.DataFrame:
    """Score every model under every transform: test accuracy and mean cross-validation accuracy.

    ``transforms`` maps a name to a function (wrapped in ``FunctionTransformer``), a ready-made
    transformer (e.g. ``PowerTransformer()``), or ``None`` for no transformation.
    Defaults to ``COMMON_TRANSFORMS``. Each transform is fitted on the training data only, and
    cross-validation refits it inside every fold so no validation data leaks into it.
    """
    transforms = COMMON_TRANSFORMS if transforms is None else transforms
    rows = {}
    for t_name, transform in transforms.items():
        transformer = to_transformer(transform)

        scores = {}
        for m_name, model in models.items():
            pipeline = make_pipeline(transformer, clone(model))
            pipeline.fit(x_train, y_train)
            scores[(m_name, "test")] = accuracy_score(y_test, pipeline.predict(x_test))
            scores[(m_name, "cv")] = cross_val_score(pipeline, x_train, y_train, scoring="accuracy", cv=cv).mean()
        rows[t_name] = scores

    return pd.DataFrame.from_dict(rows, orient="index").round(3)


SplitResult = tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]


@overload
def split_features_target(
    df: pd.DataFrame,
    target: str | int,
    features: list[str] | slice | None = None,
    test_size: float = 0.3,
    random_state: int = 0,
) -> SplitResult: ...


@overload
def split_features_target(
    x: pd.DataFrame,
    y: pd.Series,
    *,
    test_size: float = 0.3,
    random_state: int = 0,
) -> SplitResult: ...


def split_features_target(
    df: pd.DataFrame,
    target: str | int | pd.Series | None = None,
    features: list[str] | slice | None = None,
    test_size: float = 0.3,
    random_state: int = 0,
    *,
    y: pd.Series | None = None,
) -> SplitResult:
    """Return ``x_train, x_test, y_train, y_test``. Two call styles:

    1. From one DataFrame: ``split_features_target(df, target="Survived", features=["Age", "Fare"])``.
       ``target`` is a column name or position (e.g. ``-1`` for the last column).
       ``features`` is a list of column names or a positional slice (e.g. ``slice(0, 2)``);
       by default every column except the target is used.
    2. From an existing ``x`` and ``y``: ``split_features_target(x, y)`` (``y`` may be positional or keyword).
    """
    if isinstance(target, pd.Series):
        y, target = target, None

    if y is not None:
        if target is not None or features is not None:
            raise TypeError("Pass either (x, y) or (df, target[, features]), not both.")
        return train_test_split(df, y, test_size=test_size, random_state=random_state)

    if target is None:
        raise TypeError("Provide `target` (column name/position) or `y`.")

    target_name = df.columns[target] if isinstance(target, int) else target

    if features is None:
        x = df.drop(columns=target_name)
    elif isinstance(features, slice):
        x = df.iloc[:, features]
    else:
        x = df[features]

    return train_test_split(
        x,
        df[target_name],
        test_size=test_size,
        random_state=random_state,
    )


def scale(
    scaler: TransformerMixin,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit ``scaler`` on the training set only, then transform both sets into DataFrames.

    Fitting on the test set would leak its statistics into training.
    """
    scaler.fit(x_train)
    x_train_scaled = pd.DataFrame(scaler.transform(x_train), columns=x_train.columns, index=x_train.index)
    x_test_scaled = pd.DataFrame(scaler.transform(x_test), columns=x_test.columns, index=x_test.index)
    return x_train_scaled, x_test_scaled


def compare_stats(before: pd.DataFrame, after: pd.DataFrame, decimals: int = 1) -> pd.DataFrame:
    """Side-by-side ``describe()`` of the data before and after a transformation."""
    return pd.concat(
        {"before": np.round(before.describe(), decimals), "after": np.round(after.describe(), decimals)},
        axis=1,
    )


DISCRETIZE_STRATEGIES = ("uniform", "quantile", "kmeans")


def discretize(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame | None = None,
    n_bins: int | dict[str, int] = 10,
    strategy: str = "quantile",
    columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, KBinsDiscretizer]:
    """Bin ``columns`` into ordinal bin numbers; fit on ``x_train`` only.

    ``strategy`` is one of ``uniform`` (equal width), ``quantile`` (equal count) or ``kmeans``
    (1-D clusters). ``n_bins`` can be an int or ``{column: n_bins}``.
    Returns ``(train_binned, test_binned_or_None, fitted_discretizer)``; the binned frames keep the
    original index and column names, so they can be placed next to the raw values.
    """
    if strategy not in DISCRETIZE_STRATEGIES:
        raise ValueError(f"strategy must be one of {DISCRETIZE_STRATEGIES}, got {strategy!r}")
    columns = list(columns if columns is not None else x_train.columns)
    bins = [n_bins[c] for c in columns] if isinstance(n_bins, dict) else n_bins
    kbins = KBinsDiscretizer(n_bins=bins, encode="ordinal", strategy=strategy)
    train = pd.DataFrame(kbins.fit_transform(x_train[columns]), index=x_train.index, columns=columns)
    test = None
    if x_test is not None:
        test = pd.DataFrame(kbins.transform(x_test[columns]), index=x_test.index, columns=columns)
    return train, test, kbins


def bin_labels(values: pd.Series, kbins: KBinsDiscretizer, column: str | int = 0) -> pd.Series:
    """Interval label of every value, consistent with ``kbins`` bin numbers.

    ``column`` is the feature's name or position in ``kbins`` (default: the first/only one).

    ``KBinsDiscretizer`` bins are left-closed ``[a, b)`` while ``pd.cut`` defaults to ``(a, b]``,
    so use ``right=False`` and nudge the last edge up to keep the maximum in the last bin.
    """
    index = list(kbins.feature_names_in_).index(column) if isinstance(column, str) else column
    edges = kbins.bin_edges_[index].copy()
    edges[-1] = np.nextafter(edges[-1], np.inf)
    return pd.cut(values, bins=edges, right=False)


def make_missing(df: pd.DataFrame, column: str, frac: float = 0.05, random_state: int | None = 7) -> pd.DataFrame:
    """Copy of ``df`` with ``frac`` of the values in ``column`` removed at random (missing completely at random).

    Use a ``random_state`` different from the one used for the train/test split, otherwise both
    shuffle the rows the same way and all the removed values end up in the test set.
    """
    out = df.copy()
    out.loc[out.sample(frac=frac, random_state=random_state).index, column] = np.nan
    return out


def impute_variants(series: pd.Series, fills: dict[str, float | str]) -> pd.DataFrame:
    """Fill the missing values of ``series`` several ways, one column per entry of ``fills``.

    A fill is a number, or ``"mean"`` / ``"median"`` (computed from ``series`` itself, so pass the
    training data). Column names are the keys of ``fills``.
    """
    return pd.DataFrame(
        {label: series.fillna(getattr(series, fill)() if isinstance(fill, str) else fill) for label, fill in fills.items()}
    )


def imputation_summary(original: pd.Series, variants: pd.DataFrame) -> pd.DataFrame:
    """Missing count, mean, median and variance of the original column and of each imputed variant."""
    data = pd.concat([original.rename("original"), variants], axis=1)
    return pd.DataFrame(
        {
            "missing": data.isnull().sum(),
            "mean": data.mean(),
            "median": data.median(),
            "variance": data.var(),
        }
    )
