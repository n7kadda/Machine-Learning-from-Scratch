from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split


# Project configuration
RANDOM_STATE = 42
TEST_SIZE = 0.2

FEATURE_NAME = "MedInc"
TARGET_NAME = "MedHouseVal"

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
DATA_PATH = DATA_DIR / "california_housing.csv"


def load_dataset(save_csv: bool = True) -> pd.DataFrame:
    """Load the California Housing dataset.

    Parameters
    ----------
    save_csv : bool, default=True
        Whether to save the dataset locally as a CSV file.

    Returns
    -------
    pd.DataFrame
        California Housing dataset.
    """

    # Use the local dataset if it already exists.
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)

    # Download the dataset using Scikit-learn.
    housing = fetch_california_housing(as_frame=True)

    df = housing.frame.copy()

    if save_csv:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(DATA_PATH, index=False)

    return df


def inspect_dataset(df: pd.DataFrame) -> None:
    """Display basic dataset information and quality checks."""

    print("\nDATASET OVERVIEW")
    print("-" * 50)

    print(f"Number of observations: {df.shape[0]}")
    print(f"Number of columns: {df.shape[1]}")

    print("\nFirst five observations:")
    print(df.head())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nDescriptive statistics:")
    print(df.describe().round(4))

    print("\nInfinite values:")
    numeric_data = df.select_dtypes(include=np.number)
    print(np.isinf(numeric_data).sum())


def select_features(
    df: pd.DataFrame,
    feature_name: str = FEATURE_NAME,
    target_name: str = TARGET_NAME,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a single feature and its target variable."""

    if feature_name == target_name:
        raise ValueError(
            "Feature and target columns must be different."
        )

    required_columns = [feature_name, target_name]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Column '{column}' does not exist."
            )

    X = df[feature_name].to_numpy(dtype=float)
    y = df[target_name].to_numpy(dtype=float)

    if X.size < 2:
        raise ValueError(
            "At least two observations are required."
        )

    if not np.all(np.isfinite(X)):
        raise ValueError(
            "Feature contains missing or infinite values."
        )

    if not np.all(np.isfinite(y)):
        raise ValueError(
            "Target contains missing or infinite values."
        )

    return X, y


def standardize_features(
    X_train: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Standardise features using training statistics only.

    Returns
    -------
    X_train_scaled : np.ndarray
        Standardised training features.

    X_test_scaled : np.ndarray
        Standardised testing features.

    mean : float
        Training feature mean.

    std : float
        Training feature standard deviation.
    """

    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)

    for X in (X_train, X_test):
        if X.ndim != 1 or X.size == 0:
            raise ValueError(
                "Features must be non-empty 1D arrays."
            )

        if not np.all(np.isfinite(X)):
            raise ValueError(
                "Features must contain finite values."
            )

    mean = float(np.mean(X_train))
    std = float(np.std(X_train, ddof=0))

    if std == 0 or not np.isfinite(std):
        raise ValueError(
            "Training standard deviation must be positive and finite."
        )

    X_train_scaled = (X_train - mean) / std
    X_test_scaled = (X_test - mean) / std

    return X_train_scaled, X_test_scaled, mean, std


def prepare_data(
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict:
    """Load, split and standardise the regression dataset."""

    df = load_dataset()

    X, y = select_features(df)

    # Split before calculating scaling parameters.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    (
        X_train_scaled,
        X_test_scaled,
        feature_mean,
        feature_std,
    ) = standardize_features(X_train, X_test)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "feature_mean": feature_mean,
        "feature_std": feature_std,
    }


if __name__ == "__main__":

    df = load_dataset()

    inspect_dataset(df)

    data = prepare_data()

    print("\nDATA PREPARATION SUMMARY")
    print("-" * 50)

    print("Training samples:", len(data["X_train"]))
    print("Testing samples:", len(data["X_test"]))

    print(
        "Training feature mean:",
        round(data["feature_mean"], 6),
    )

    print(
        "Training feature standard deviation:",
        round(data["feature_std"], 6),
    )

    print(
        "Scaled training mean:",
        round(np.mean(data["X_train_scaled"]), 6),
    )

    print(
        "Scaled training standard deviation:",
        round(np.std(data["X_train_scaled"]), 6),
    )

    print("\nData preparation completed successfully.")
