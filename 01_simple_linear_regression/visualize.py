
import numpy as np
import pandas as pd

from src import SimpleLinearRegression

from src.data_preparation import prepare_data

from src.visualizations import (
    configure_style,
    plot_regression_line,
    plot_actual_vs_predicted,
    plot_residuals,
    plot_residual_distribution,
    plot_loss_convergence,
    plot_learning_rate_comparison,
    plot_model_performance,
    plot_training_time,
)

from train import (
    train_models,
    generate_predictions,
    create_evaluation_table,
    create_baseline_table,
)


LEARNING_RATES = [
    0.001,
    0.01,
    0.1,
    0.5,
    1.1,
]

EXPERIMENT_ITERATIONS = 100


def run_learning_rate_experiment(
    X_train_scaled,
    y_train,
    learning_rates=LEARNING_RATES,
    n_iterations=EXPERIMENT_ITERATIONS,
) -> dict:
    """Investigate the effect of different learning rates."""

    results = {}

    for learning_rate in learning_rates:

        model = SimpleLinearRegression(
            method="gradient_descent",
            learning_rate=learning_rate,
            n_iterations=n_iterations,
            tolerance=1e-8,
        )

        model.fit(
            X_train_scaled,
            y_train,
        )

        history = np.asarray(
            model.loss_history_
        )

        # A finite loss can still indicate divergence.
        if history[-1] > history[0]:
            status = "Diverging"

        elif model.converged_:
            status = "Converged"

        else:
            status = "Iteration limit"

        results[learning_rate] = {
            "loss_history": history,
            "initial_loss": history[0],
            "final_loss": history[-1],
            "iterations": model.n_iterations_,
            "converged": model.converged_,
            "status": status,
        }

    return results


def create_learning_rate_table(
    learning_rate_results,
) -> pd.DataFrame:
    """Summarise the learning rate experiment."""

    rows = []

    for learning_rate, result in (
        learning_rate_results.items()
    ):

        rows.append({
            "Learning Rate": learning_rate,
            "Initial Loss": result["initial_loss"],
            "Final Loss": result["final_loss"],
            "Iterations": result["iterations"],
            "Converged": result["converged"],
            "Status": result["status"],
        })

    return pd.DataFrame(rows)


def generate_all_visualizations(
    data,
    models,
    predictions,
    show: bool = False,
) -> list:
    """Generate and save all project visualisations."""

    configure_style()

    ols_model = models["ols_model"]
    gd_model = models["gd_model"]

    evaluation_table = create_evaluation_table(
        predictions,
        data,
    )

    baseline_table = create_baseline_table(data)

    comparison_table = pd.concat(
        [
            evaluation_table[
                evaluation_table["Dataset"] == "Testing"
            ],
            baseline_table,
        ],
        ignore_index=True,
    )

    learning_rate_results = run_learning_rate_experiment(
        data["X_train_scaled"],
        data["y_train"],
    )

    learning_rate_table = create_learning_rate_table(
        learning_rate_results
    )

    print("\nLEARNING RATE EXPERIMENT")
    print("-" * 70)

    print(
        learning_rate_table.to_string(
            index=False,
            float_format=lambda x: f"{x:.6g}",
        )
    )

    generated_files = []

    # 01 — Regression line
    generated_files.append(
        plot_regression_line(
            data["X_train"],
            data["y_train"],
            ols_model,
            gd_model,
            data["feature_mean"],
            data["feature_std"],
            show=show,
        )
    )

    # 02 — Actual vs predicted
    generated_files.append(
        plot_actual_vs_predicted(
            data["y_test"],
            predictions["ols_test"],
            predictions["gd_test"],
            show=show,
        )
    )

    # 03 — Residual analysis
    generated_files.append(
        plot_residuals(
            data["y_test"],
            predictions["ols_test"],
            show=show,
        )
    )

    # 04 — Residual distribution
    generated_files.append(
        plot_residual_distribution(
            data["y_test"],
            predictions["ols_test"],
            show=show,
        )
    )

    # 05 — Gradient Descent convergence
    generated_files.append(
        plot_loss_convergence(
            gd_model,
            ols_model,
            show=show,
        )
    )

    # 06 — Learning rate comparison
    generated_files.append(
        plot_learning_rate_comparison(
            learning_rate_results,
            ols_model.loss_history_[-1],
            show=show,
        )
    )

    # 07 — Model performance
    generated_files.append(
        plot_model_performance(
            comparison_table,
            show=show,
        )
    )

    # 08 — Training time
    generated_files.append(
        plot_training_time(
            models,
            show=show,
        )
    )

    return generated_files


def main() -> None:
    """Execute the complete visualisation pipeline."""

    print("=" * 70)
    print("SIMPLE LINEAR REGRESSION — VISUALISATIONS")
    print("=" * 70)

    # Prepare data.
    data = prepare_data()

    # Train models.
    models = train_models(data)

    # Generate predictions.
    predictions = generate_predictions(
        models,
        data,
    )

    # Generate and export figures.
    generated_files = generate_all_visualizations(
        data,
        models,
        predictions,
    )

    print("\nGENERATED VISUALISATIONS")
    print("-" * 70)

    for index, path in enumerate(
        generated_files,
        start=1,
    ):
        print(f"{index:02d}. {path.name}")

    print(
        f"\nSuccessfully generated "
        f"{len(generated_files)} visualisations."
    )

    print(
        f"Output directory: "
        f"{generated_files[0].parent}"
    )


if __name__ == "__main__":
    main()
