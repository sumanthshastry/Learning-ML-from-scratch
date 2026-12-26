import numpy as np
import pandas as pd
from sklearn.base import TransformerMixin
from sklearn.model_selection import train_test_split


def split_features_target(
    df: pd.DataFrame,
    target: str | int,
    features: list[str] | slice | None = None,
    test_size: float = 0.3,
    random_state: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Return ``x_train, x_test, y_train, y_test``.

    ``target`` is a column name or position (e.g. ``-1`` for the last column).
    ``features`` is a list of column names or a positional slice (e.g. ``slice(0, 2)``);
    by default every column except the target is used.
    """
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
