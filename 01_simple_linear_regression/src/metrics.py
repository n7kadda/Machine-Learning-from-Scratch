import numpy as np


def _validate_inputs(y_true, y_pred):
    """Validate actual and predicted target arrays."""

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError(
            "y_true and y_pred must be one-dimensional."
        )

    if y_true.size == 0 or y_pred.size == 0:
        raise ValueError("Input arrays cannot be empty.")

    if y_true.shape != y_pred.shape:
        raise ValueError(
            "y_true and y_pred must have the same shape."
        )

    if not np.all(np.isfinite(y_true)):
        raise ValueError("y_true contains non-finite values.")

    if not np.all(np.isfinite(y_pred)):
        raise ValueError("y_pred contains non-finite values.")

    return y_true, y_pred


def mean_absolute_error(y_true, y_pred) -> float:
    """Calculate Mean Absolute Error."""

    y_true, y_pred = _validate_inputs(y_true, y_pred)

    return float(np.mean(np.abs(y_true - y_pred)))


def mean_squared_error(y_true, y_pred) -> float:
    """Calculate Mean Squared Error."""

    y_true, y_pred = _validate_inputs(y_true, y_pred)

    return float(np.mean((y_true - y_pred) ** 2))


def root_mean_squared_error(y_true, y_pred) -> float:
    """Calculate Root Mean Squared Error."""

    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def r2_score(y_true, y_pred) -> float:
    """Calculate the coefficient of determination.

    For constant target values, return 1.0 for perfect
    predictions and 0.0 otherwise.
    """

    y_true, y_pred = _validate_inputs(y_true, y_pred)

    if y_true.size < 2:
        raise ValueError(
            "R-squared requires at least two observations."
        )

    ss_res = np.sum((y_true - y_pred) ** 2)

    ss_tot = np.sum(
        (y_true - np.mean(y_true)) ** 2
    )

    # Handle constant target values.
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0

    return float(1 - (ss_res / ss_tot))
