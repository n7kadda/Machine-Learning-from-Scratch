from time import perf_counter

import numpy as np
import pandas as pd

from src import (
    SimpleLinearRegression,
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
    r2_score,
)

from src.data_preparation import prepare_data


# Gradient descent configuration
LEARNING_RATE = 0.01
N_ITERATIONS = 10000
TOLERANCE = 1e-8

# California Housing target is measured in $100,000.
TARGET_UNIT = 100_000


def evaluate_model(y_true, y_pred) -> dict:
    """Calculate regression evaluation metrics."""

    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mean_squared_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def convert_coefficients(
    weight: float,
    bias: float,
    feature_mean: float,
    feature_std: float,
) -> tuple[float, float]:
    """Convert standardised coefficients to original feature units."""

    if not np.isfinite(feature_std) or feature_std <= 0:
        raise ValueError(
            "Feature standard deviation must be positive and finite."
        )

    original_weight = weight / feature_std

    original_bias = bias - original_weight * feature_mean

    return original_weight, original_bias


def train_models(data: dict) -> dict:
    """Train OLS and Gradient Descent models."""

    X_train = data["X_train"]
    X_train_scaled = data["X_train_scaled"]
    y_train = data["y_train"]

    # Ordinary Least Squares
    ols_model = SimpleLinearRegression(method="ols")

    start_time = perf_counter()

    ols_model.fit(X_train, y_train)

    ols_training_time = perf_counter() - start_time

    # Batch Gradient Descent
    gd_model = SimpleLinearRegression(
        method="gradient_descent",
        learning_rate=LEARNING_RATE,
        n_iterations=N_ITERATIONS,
        tolerance=TOLERANCE,
    )

    start_time = perf_counter()

    gd_model.fit(X_train_scaled, y_train)

    gd_training_time = perf_counter() - start_time

    return {
        "ols_model": ols_model,
        "gd_model": gd_model,
        "ols_training_time": ols_training_time,
        "gd_training_time": gd_training_time,
    }


def generate_predictions(
    models: dict,
    data: dict,
) -> dict:
    """Generate training and testing predictions."""

    ols_model = models["ols_model"]
    gd_model = models["gd_model"]

    return {
        "ols_train": ols_model.predict(
            data["X_train"]
        ),
        "ols_test": ols_model.predict(
            data["X_test"]
        ),
        "gd_train": gd_model.predict(
            data["X_train_scaled"]
        ),
        "gd_test": gd_model.predict(
            data["X_test_scaled"]
        ),
    }


def create_evaluation_table(
    predictions: dict,
    data: dict,
) -> pd.DataFrame:
    """Create a comparison of training and testing metrics."""

    results = []

    configurations = [
        ("OLS", "Training", "ols_train", "y_train"),
        ("OLS", "Testing", "ols_test", "y_test"),
        (
            "Gradient Descent",
            "Training",
            "gd_train",
            "y_train",
        ),
        (
            "Gradient Descent",
            "Testing",
            "gd_test",
            "y_test",
        ),
    ]

    for model_name, dataset, pred_key, target_key in configurations:

        metrics = evaluate_model(
            data[target_key],
            predictions[pred_key],
        )

        results.append({
            "Model": model_name,
            "Dataset": dataset,
            **metrics,
        })

    return pd.DataFrame(results)


def create_coefficient_table(
    models: dict,
    data: dict,
) -> pd.DataFrame:
    """Compare model coefficients in original feature units."""

    ols_model = models["ols_model"]
    gd_model = models["gd_model"]

    gd_weight, gd_bias = convert_coefficients(
        gd_model.weight_,
        gd_model.bias_,
        data["feature_mean"],
        data["feature_std"],
    )

    return pd.DataFrame([
        {
            "Model": "OLS",
            "Weight": ols_model.weight_,
            "Bias": ols_model.bias_,
            "Converged": ols_model.converged_,
            "Iterations": ols_model.n_iterations_,
            "Training Time (s)": models["ols_training_time"],
        },
        {
            "Model": "Gradient Descent",
            "Weight": gd_weight,
            "Bias": gd_bias,
            "Converged": gd_model.converged_,
            "Iterations": gd_model.n_iterations_,
            "Training Time (s)": models["gd_training_time"],
        },
    ])


def create_baseline_table(data: dict) -> pd.DataFrame:
    """Evaluate a baseline that predicts the training target mean."""

    baseline_value = np.mean(data["y_train"])

    baseline_predictions = np.full(
        data["y_test"].shape,
        baseline_value,
        dtype=float,
    )

    metrics = evaluate_model(
        data["y_test"],
        baseline_predictions,
    )

    return pd.DataFrame([{
        "Model": "Mean Baseline",
        "Dataset": "Testing",
        **metrics,
    }])


def main() -> None:
    """Execute the complete model training pipeline."""

    print("=" * 70)
    print("SIMPLE LINEAR REGRESSION FROM SCRATCH")
    print("=" * 70)

    # Step 1: Prepare data
    data = prepare_data()

    print("\nDATASET SUMMARY")
    print("-" * 70)
    print("Training samples:", len(data["X_train"]))
    print("Testing samples:", len(data["X_test"]))

    # Step 2: Train models
    models = train_models(data)

    # Step 3: Generate predictions
    predictions = generate_predictions(models, data)

    # Step 4: Compare coefficients
    coefficient_table = create_coefficient_table(
        models,
        data,
    )

    print("\nMODEL COEFFICIENTS")
    print("-" * 70)
    print(
        coefficient_table.round(6).to_string(index=False)
    )

    # Step 5: Evaluate models
    evaluation_table = create_evaluation_table(
        predictions,
        data,
    )

    print("\nMODEL EVALUATION")
    print("-" * 70)
    print(
        evaluation_table.round(6).to_string(index=False)
    )

    # Step 6: Evaluate baseline
    baseline_table = create_baseline_table(data)

    print("\nBASELINE EVALUATION")
    print("-" * 70)
    print(
        baseline_table.round(6).to_string(index=False)
    )

    # Step 7: Interpret prediction errors in dollars
    test_results = evaluation_table[
        evaluation_table["Dataset"] == "Testing"
    ].copy()

    test_results["MAE ($)"] = (
        test_results["MAE"] * TARGET_UNIT
    )

    test_results["RMSE ($)"] = (
        test_results["RMSE"] * TARGET_UNIT
    )

    print("\nTESTING ERRORS IN DOLLARS")
    print("-" * 70)
    print(
        test_results[
            ["Model", "MAE ($)", "RMSE ($)"]
        ].round(2).to_string(index=False)
    )

    # Step 8: Compare predictions
    prediction_difference = np.max(
        np.abs(
            predictions["ols_test"]
            - predictions["gd_test"]
        )
    )

    predictions_match = np.allclose(
        predictions["ols_test"],
        predictions["gd_test"],
        atol=1e-6,
        rtol=0,
    )

    print("\nPREDICTION COMPARISON")
    print("-" * 70)

    print(
        "Maximum absolute prediction difference:",
        f"{prediction_difference:.10f}",
    )

    print(
        "Predictions approximately equal:",
        predictions_match,
    )

    # Step 9: Report gradient descent convergence
    gd_model = models["gd_model"]

    print("\nGRADIENT DESCENT CONVERGENCE")
    print("-" * 70)

    print("Converged:", gd_model.converged_)
    print("Iterations:", gd_model.n_iterations_)

    print(
        "Initial loss:",
        f"{gd_model.loss_history_[0]:.8f}",
    )

    print(
        "Final loss:",
        f"{gd_model.loss_history_[-1]:.8f}",
    )

    print("\nTraining and evaluation completed successfully.")


if __name__ == "__main__":
    main()
