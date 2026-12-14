
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


# Output directory
BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "visualisations"

# Consistent project colours
COLORS = {
    "ols": "#2563EB",
    "gd": "#059669",
    "data": "#64748B",
    "reference": "#DC2626",
    "baseline": "#64748B",
}

TARGET_UNIT = 100_000


def configure_style() -> None:
    """Configure a consistent visualisation style."""

    sns.set_theme(
        style="whitegrid",
        context="notebook",
        font="DejaVu Sans",
    )

    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_figure(
    fig,
    filename: str,
    show: bool = False,
) -> Path:
    """Save a figure and optionally display it."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / filename

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    if show:
        plt.show()

    plt.close(fig)

    return output_path


def plot_regression_line(
    X,
    y,
    ols_model,
    gd_model,
    feature_mean,
    feature_std,
    show: bool = False,
) -> Path:
    """Plot actual observations and both regression lines."""

    X = np.asarray(X)
    y = np.asarray(y)

    x_line = np.linspace(
        X.min(),
        X.max(),
        300,
    )

    ols_line = ols_model.predict(x_line)

    x_line_scaled = (
        x_line - feature_mean
    ) / feature_std

    gd_line = gd_model.predict(x_line_scaled)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(
        X,
        y,
        alpha=0.18,
        s=12,
        color=COLORS["data"],
        label="Actual observations",
        rasterized=True,
    )

    ax.plot(
        x_line,
        ols_line,
        color=COLORS["ols"],
        linewidth=3,
        label="Ordinary Least Squares",
    )

    ax.plot(
        x_line,
        gd_line,
        color=COLORS["gd"],
        linewidth=2,
        linestyle="--",
        label="Gradient Descent",
    )

    ax.set_title("Simple Linear Regression — Best-Fit Line")

    ax.set_xlabel("Median Household Income ($10,000)")
    ax.set_ylabel("Median House Value ($100,000)")

    ax.legend()

    return save_figure(
        fig,
        "01_regression_line.png",
        show,
    )


def plot_actual_vs_predicted(
    y_true,
    ols_predictions,
    gd_predictions,
    show: bool = False,
) -> Path:
    """Compare actual and predicted target values."""

    y_true = np.asarray(y_true)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 6),
        sharex=True,
        sharey=True,
    )

    lower = min(
        np.min(y_true),
        np.min(ols_predictions),
        np.min(gd_predictions),
    )

    upper = max(
        np.max(y_true),
        np.max(ols_predictions),
        np.max(gd_predictions),
    )

    configurations = [
        (
            axes[0],
            ols_predictions,
            "Ordinary Least Squares",
            COLORS["ols"],
        ),
        (
            axes[1],
            gd_predictions,
            "Gradient Descent",
            COLORS["gd"],
        ),
    ]

    for ax, predictions, title, color in configurations:

        ax.scatter(
            y_true,
            predictions,
            alpha=0.25,
            s=15,
            color=color,
        )

        ax.plot(
            [lower, upper],
            [lower, upper],
            linestyle="--",
            linewidth=2,
            color=COLORS["reference"],
            label="Perfect prediction",
        )

        ax.set_title(title)
        ax.set_xlabel("Actual House Value ($100,000)")

        ax.set_xlim(lower, upper)
        ax.set_ylim(lower, upper)

        ax.set_aspect("equal", adjustable="box")

        ax.legend()

    axes[0].set_ylabel(
        "Predicted House Value ($100,000)"
    )

    fig.suptitle(
        "Actual vs Predicted House Values",
        fontsize=17,
        fontweight="bold",
    )

    return save_figure(
        fig,
        "02_actual_vs_predicted.png",
        show,
    )


def plot_residuals(
    y_true,
    y_pred,
    show: bool = False,
) -> Path:
    """Plot residuals against predicted values."""

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    residuals = y_true - y_pred

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(
        y_pred,
        residuals,
        alpha=0.25,
        s=15,
        color=COLORS["ols"],
    )

    ax.axhline(
        y=0,
        color=COLORS["reference"],
        linestyle="--",
        linewidth=2,
        label="Zero residual",
    )

    ax.set_title("Residuals vs Predicted Values — OLS")

    ax.set_xlabel(
        "Predicted House Value ($100,000)"
    )

    ax.set_ylabel("Residual ($100,000)")

    ax.legend()

    return save_figure(
        fig,
        "03_residual_plot.png",
        show,
    )


def plot_residual_distribution(
    y_true,
    y_pred,
    show: bool = False,
) -> Path:
    """Visualise the distribution of prediction errors."""

    residuals = (
        np.asarray(y_true)
        - np.asarray(y_pred)
    )

    residual_mean = np.mean(residuals)

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.histplot(
        residuals,
        bins=50,
        kde=True,
        color=COLORS["ols"],
        alpha=0.65,
        ax=ax,
    )

    ax.axvline(
        x=0,
        color=COLORS["reference"],
        linestyle="--",
        linewidth=2,
        label="Zero residual",
    )

    ax.axvline(
        x=residual_mean,
        color=COLORS["gd"],
        linewidth=2,
        label=f"Mean residual: {residual_mean:.4f}",
    )

    ax.set_title("Distribution of Testing Residuals")

    ax.set_xlabel("Residual ($100,000)")
    ax.set_ylabel("Frequency")

    ax.legend()

    return save_figure(
        fig,
        "04_residual_distribution.png",
        show,
    )


def plot_loss_convergence(
    gd_model,
    ols_model,
    show: bool = False,
) -> Path:
    """Plot Gradient Descent loss and the OLS optimum."""

    loss_history = np.asarray(
        gd_model.loss_history_
    )

    iterations = np.arange(
        len(loss_history)
    )

    optimal_loss = ols_model.loss_history_[-1]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        iterations,
        loss_history,
        color=COLORS["gd"],
        linewidth=2.5,
        label="Gradient Descent loss",
    )

    ax.axhline(
        y=optimal_loss,
        color=COLORS["ols"],
        linestyle="--",
        linewidth=2,
        label=f"OLS minimum MSE: {optimal_loss:.4f}",
    )

    ax.set_title("Gradient Descent — Loss Convergence")

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Mean Squared Error")

    ax.legend()

    return save_figure(
        fig,
        "05_loss_convergence.png",
        show,
    )


def plot_learning_rate_comparison(
    learning_rate_results,
    optimal_loss,
    show: bool = False,
) -> Path:
    """Compare training loss for different learning rates."""

    fig, ax = plt.subplots(figsize=(11, 6))

    palette = sns.color_palette(
        "colorblind",
        n_colors=len(learning_rate_results),
    )

    for (learning_rate, result), color in zip(
        learning_rate_results.items(),
        palette,
    ):

        history = np.asarray(
            result["loss_history"]
        )

        iterations = np.arange(
            len(history)
        )

        label = (
            f"Learning rate = {learning_rate:g}"
            f" ({result['status']})"
        )

        ax.plot(
            iterations,
            history,
            linewidth=2,
            color=color,
            label=label,
        )

    ax.axhline(
        y=optimal_loss,
        color=COLORS["ols"],
        linestyle="--",
        linewidth=2,
        label="OLS minimum MSE",
    )

    ax.set_yscale("log")

    ax.set_title("Effect of Learning Rate on Gradient Descent")

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Mean Squared Error (Log Scale)")

    ax.legend()

    return save_figure(
        fig,
        "06_learning_rate_comparison.png",
        show,
    )


def plot_model_performance(
    comparison_table,
    show: bool = False,
) -> Path:
    """Compare testing metrics using separate panels."""

    metrics = ["MAE", "MSE", "RMSE", "R2"]

    titles = [
        "Mean Absolute Error",
        "Mean Squared Error",
        "Root Mean Squared Error",
        "R² Score",
    ]

    units = [
        "Target units",
        "Squared target units",
        "Target units",
        "R²",
    ]

    model_colors = {
        "OLS": COLORS["ols"],
        "Gradient Descent": COLORS["gd"],
        "Mean Baseline": COLORS["baseline"],
    }

    colors = [
        model_colors[name]
        for name in comparison_table["Model"]
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 9),
    )

    for ax, metric, title, unit in zip(
        axes.flat,
        metrics,
        titles,
        units,
    ):

        bars = ax.bar(
            comparison_table["Model"],
            comparison_table[metric],
            color=colors,
            width=0.6,
        )

        ax.bar_label(
            bars,
            fmt="%.4f",
            padding=4,
            fontsize=10,
        )

        ax.set_title(title)
        ax.set_ylabel(unit)

        ax.tick_params(
            axis="x",
            labelrotation=12,
        )

        ax.axhline(
            y=0,
            color="#333333",
            linewidth=0.8,
        )

        ax.margins(y=0.2)

    fig.suptitle(
        "Testing Performance — Model Comparison",
        fontsize=17,
        fontweight="bold",
    )

    return save_figure(
        fig,
        "07_model_performance.png",
        show,
    )


def plot_training_time(
    models,
    show: bool = False,
) -> Path:
    """Compare illustrative model fitting times."""

    model_names = [
        "Ordinary Least Squares",
        "Gradient Descent",
    ]

    # Convert seconds to milliseconds.
    training_times = [
        models["ols_training_time"] * 1000,
        models["gd_training_time"] * 1000,
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        model_names,
        training_times,
        color=[
            COLORS["ols"],
            COLORS["gd"],
        ],
        width=0.5,
    )

    ax.bar_label(
        bars,
        fmt="%.3f ms",
        padding=5,
    )

    ax.set_title("Model Training Time Comparison")

    ax.set_ylabel("Training Time (Milliseconds)")

    ax.margins(y=0.2)

    ax.text(
        0.5,
        -0.15,
        "Single-run fitting times; hardware dependent.",
        transform=ax.transAxes,
        ha="center",
        fontsize=9,
        color="#64748B",
    )

    return save_figure(
        fig,
        "08_training_time.png",
        show,
    )
