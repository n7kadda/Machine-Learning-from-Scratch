from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error as sklearn_mae,
    mean_squared_error as sklearn_mse,
    root_mean_squared_error as sklearn_rmse,
    r2_score as sklearn_r2,
)

from src import SimpleLinearRegression

from src.data_preparation import prepare_data

from src.visualizations import (
    configure_style,
    save_figure,
    COLORS,
)

from train import (
    train_models,
    evaluate_model,
    convert_coefficients,
    LEARNING_RATE,
    N_ITERATIONS,
    TOLERANCE,
)


OLS_ATOL = 1e-10
GD_ATOL = 1e-6
METRIC_ATOL = 1e-10

N_REPEATS = 20
N_WARMUP = 3

SKLEARN_COLOR = "#D97706"


def train_sklearn_model(data: dict) -> LinearRegression:
    """Train the reference Scikit-learn regression model."""

    model = LinearRegression()

    model.fit(
        data["X_train"].reshape(-1, 1),
        data["y_train"],
    )

    return model


def compare_coefficients(
    models: dict,
    sklearn_model,
    data: dict,
) -> pd.DataFrame:
    """Compare coefficients in original feature units."""

    ols_model = models["ols_model"]
    gd_model = models["gd_model"]

    gd_weight, gd_bias = convert_coefficients(
        gd_model.weight_,
        gd_model.bias_,
        data["feature_mean"],
        data["feature_std"],
    )

    reference_weight = float(
        sklearn_model.coef_[0]
    )

    reference_bias = float(
        sklearn_model.intercept_
    )

    configurations = [
        (
            "Our OLS",
            ols_model.weight_,
            ols_model.bias_,
            OLS_ATOL,
        ),
        (
            "Our Gradient Descent",
            gd_weight,
            gd_bias,
            GD_ATOL,
        ),
        (
            "Scikit-learn",
            reference_weight,
            reference_bias,
            OLS_ATOL,
        ),
    ]

    rows = []

    for name, weight, bias, tolerance in configurations:

        weight_difference = abs(
            weight - reference_weight
        )

        bias_difference = abs(
            bias - reference_bias
        )

        rows.append({
            "Model": name,
            "Weight": weight,
            "Bias": bias,
            "Weight Difference": weight_difference,
            "Bias Difference": bias_difference,
            "Match": (
                weight_difference <= tolerance
                and bias_difference <= tolerance
            ),
        })

    return pd.DataFrame(rows)


def compare_predictions(
    models: dict,
    sklearn_model,
    data: dict,
) -> tuple[dict, pd.DataFrame]:
    """Compare testing predictions against Scikit-learn."""

    predictions = {
        "Our OLS": models["ols_model"].predict(
            data["X_test"]
        ),
        "Our Gradient Descent": models["gd_model"].predict(
            data["X_test_scaled"]
        ),
        "Scikit-learn": sklearn_model.predict(
            data["X_test"].reshape(-1, 1)
        ),
    }

    reference = predictions["Scikit-learn"]

    rows = []

    for name, values in predictions.items():

        differences = np.abs(
            values - reference
        )

        tolerance = (
            GD_ATOL
            if name == "Our Gradient Descent"
            else OLS_ATOL
        )

        rows.append({
            "Model": name,
            "Mean Absolute Difference": np.mean(
                differences
            ),
            "Maximum Absolute Difference": np.max(
                differences
            ),
            "Match": np.allclose(
                values,
                reference,
                atol=tolerance,
                rtol=0,
            ),
        })

    return predictions, pd.DataFrame(rows)


def compare_model_performance(
    y_true,
    predictions: dict,
) -> pd.DataFrame:
    """Evaluate all three models using custom metrics."""

    rows = []

    for name, values in predictions.items():

        metrics = evaluate_model(
            y_true,
            values,
        )

        rows.append({
            "Model": name,
            **metrics,
        })

    return pd.DataFrame(rows)


def validate_custom_metrics(
    y_true,
    y_pred,
) -> pd.DataFrame:
    """Compare custom metrics with Scikit-learn metrics."""

    custom_metrics = evaluate_model(
        y_true,
        y_pred,
    )

    reference_metrics = {
        "MAE": sklearn_mae(y_true, y_pred),
        "MSE": sklearn_mse(y_true, y_pred),
        "RMSE": sklearn_rmse(y_true, y_pred),
        "R2": sklearn_r2(y_true, y_pred),
    }

    rows = []

    for metric, custom_value in custom_metrics.items():

        reference_value = reference_metrics[metric]

        difference = abs(
            custom_value - reference_value
        )

        rows.append({
            "Metric": metric,
            "Our Implementation": custom_value,
            "Scikit-learn": reference_value,
            "Absolute Difference": difference,
            "Match": np.isclose(
                custom_value,
                reference_value,
                atol=METRIC_ATOL,
                rtol=0,
            ),
        })

    return pd.DataFrame(rows)


def benchmark_runtime(
    data: dict,
    n_repeats: int = N_REPEATS,
    n_warmup: int = N_WARMUP,
) -> pd.DataFrame:
    """Benchmark fitting and prediction using repeated runs."""

    if n_repeats < 1 or n_warmup < 0:
        raise ValueError(
            "Invalid benchmark repetition settings."
        )

    X_train = data["X_train"]
    X_test = data["X_test"]

    X_train_scaled = data["X_train_scaled"]
    X_test_scaled = data["X_test_scaled"]

    y_train = data["y_train"]

    # Prepare input shapes outside the timed operations.
    X_train_2d = X_train.reshape(-1, 1)
    X_test_2d = X_test.reshape(-1, 1)

    configurations = [
        (
            "Our OLS",
            lambda: SimpleLinearRegression(
                method="ols"
            ),
            X_train,
            X_test,
        ),
        (
            "Our Gradient Descent",
            lambda: SimpleLinearRegression(
                method="gradient_descent",
                learning_rate=LEARNING_RATE,
                n_iterations=N_ITERATIONS,
                tolerance=TOLERANCE,
            ),
            X_train_scaled,
            X_test_scaled,
        ),
        (
            "Scikit-learn",
            lambda: LinearRegression(),
            X_train_2d,
            X_test_2d,
        ),
    ]

    rows = []

    for name, factory, train_X, test_X in configurations:

        # Warm-up runs.
        for _ in range(n_warmup):

            model = factory()

            model.fit(train_X, y_train)
            model.predict(test_X)

        fit_times = []
        prediction_times = []

        for _ in range(n_repeats):

            # Create a fresh model for each repetition.
            model = factory()

            start_time = perf_counter()

            model.fit(train_X, y_train)

            fit_times.append(
                (perf_counter() - start_time) * 1000
            )

            start_time = perf_counter()

            model.predict(test_X)

            prediction_times.append(
                (perf_counter() - start_time) * 1000
            )

        rows.append({
            "Model": name,
            "Fit Mean (ms)": np.mean(fit_times),
            "Fit Median (ms)": np.median(fit_times),
            "Fit Std (ms)": np.std(fit_times),
            "Predict Mean (ms)": np.mean(
                prediction_times
            ),
            "Predict Median (ms)": np.median(
                prediction_times
            ),
            "Predict Std (ms)": np.std(
                prediction_times
            ),
            "Repetitions": n_repeats,
        })

    return pd.DataFrame(rows)


def plot_sklearn_comparison(
    performance_table,
    show: bool = False,
):
    """Visualise testing performance across implementations."""

    configure_style()

    metrics = ["MAE", "MSE", "RMSE", "R2"]

    titles = [
        "Mean Absolute Error",
        "Mean Squared Error",
        "Root Mean Squared Error",
        "R² Score",
    ]

    colors = [
        COLORS["ols"],
        COLORS["gd"],
        SKLEARN_COLOR,
    ]

    labels = [
        "Our OLS",
        "Our GD",
        "Scikit-learn",
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 9),
    )

    for ax, metric, title in zip(
        axes.flat,
        metrics,
        titles,
    ):

        bars = ax.bar(
            labels,
            performance_table[metric],
            color=colors,
            width=0.6,
        )

        ax.bar_label(
            bars,
            fmt="%.6f",
            padding=4,
        )

        ax.set_title(title)

        ax.axhline(
            0,
            color="#333333",
            linewidth=0.8,
        )

        ax.margins(y=0.2)

    fig.suptitle(
        "From-Scratch Implementation vs Scikit-learn",
        fontsize=17,
        fontweight="bold",
    )

    return save_figure(
        fig,
        "09_sklearn_comparison.png",
        show,
    )


def plot_runtime_benchmark(
    runtime_table,
    show: bool = False,
):
    """Visualise median fitting and prediction times."""

    configure_style()

    labels = [
        "Our OLS",
        "Our GD",
        "Scikit-learn",
    ]

    colors = [
        COLORS["ols"],
        COLORS["gd"],
        SKLEARN_COLOR,
    ]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 6),
    )

    configurations = [
        (
            axes[0],
            "Fit Median (ms)",
            "Median Training Time",
        ),
        (
            axes[1],
            "Predict Median (ms)",
            "Median Prediction Time",
        ),
    ]

    for ax, column, title in configurations:

        bars = ax.bar(
            labels,
            runtime_table[column],
            color=colors,
            width=0.6,
        )

        ax.bar_label(
            bars,
            fmt="%.4f ms",
            padding=4,
        )

        ax.set_title(title)
        ax.set_ylabel("Milliseconds")

        ax.margins(y=0.25)

    fig.suptitle(
        "Computational Performance Benchmark",
        fontsize=17,
        fontweight="bold",
    )

    fig.text(
        0.5,
        0.01,
        "Median repeated-run timings; hardware dependent.",
        ha="center",
        fontsize=10,
    )

    return save_figure(
        fig,
        "10_runtime_benchmark.png",
        show,
    )


def run_benchmark(data=None) -> dict:
    """Execute the complete Scikit-learn comparison."""

    if data is None:
        data = prepare_data()

    # Train our implementations.
    models = train_models(data)

    # Train the reference implementation.
    sklearn_model = train_sklearn_model(data)

    coefficient_table = compare_coefficients(
        models,
        sklearn_model,
        data,
    )

    predictions, prediction_table = compare_predictions(
        models,
        sklearn_model,
        data,
    )

    performance_table = compare_model_performance(
        data["y_test"],
        predictions,
    )

    metric_table = validate_custom_metrics(
        data["y_test"],
        predictions["Our OLS"],
    )

    runtime_table = benchmark_runtime(data)

    return {
        "models": models,
        "sklearn_model": sklearn_model,
        "predictions": predictions,
        "coefficient_table": coefficient_table,
        "prediction_table": prediction_table,
        "performance_table": performance_table,
        "metric_table": metric_table,
        "runtime_table": runtime_table,
    }


def main() -> None:
    """Run, report and verify benchmark results."""

    print("=" * 75)
    print("SIMPLE LINEAR REGRESSION — SCIKIT-LEARN BENCHMARK")
    print("=" * 75)

    results = run_benchmark()

    sections = [
        (
            "COEFFICIENT COMPARISON",
            "coefficient_table",
        ),
        (
            "PREDICTION COMPARISON",
            "prediction_table",
        ),
        (
            "MODEL PERFORMANCE",
            "performance_table",
        ),
        (
            "CUSTOM METRIC VALIDATION",
            "metric_table",
        ),
        (
            "RUNTIME BENCHMARK",
            "runtime_table",
        ),
    ]

    for title, key in sections:

        print(f"\n{title}")
        print("-" * 75)

        print(
            results[key].to_string(
                index=False,
                float_format=lambda x: f"{x:.10g}",
            )
        )

    # Numerical validation.
    assert results["coefficient_table"]["Match"].all(), (
        "Coefficient comparison failed."
    )

    assert results["prediction_table"]["Match"].all(), (
        "Prediction comparison failed."
    )

    assert results["metric_table"]["Match"].all(), (
        "Custom metric validation failed."
    )

    assert results["models"]["gd_model"].converged_, (
        "Gradient Descent did not converge."
    )

    # Generate benchmark visualisations.
    comparison_path = plot_sklearn_comparison(
        results["performance_table"]
    )

    runtime_path = plot_runtime_benchmark(
        results["runtime_table"]
    )

    print("\nGENERATED VISUALISATIONS")
    print("-" * 75)

    print(comparison_path.name)
    print(runtime_path.name)

    print("\nAll benchmark validation checks passed!")

    print(
        "Our implementations agree with Scikit-learn "
        "within the specified numerical tolerances."
    )


if __name__ == "__main__":
    main()
