# 01 — Simple Linear Regression from Scratch

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy) ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Benchmarking-orange)

## Overview

Simple Linear Regression implemented independently using Python and NumPy through Ordinary Least Squares (OLS) and Batch Gradient Descent (GD). The project predicts median house values from median household income using California Housing data and validates both implementations against Scikit-learn.

## Mathematical Foundations

$$\hat y=wx+b$$

The objective is to minimise mean squared error:

$$J(w,b)=\frac1n\sum_{i=1}^n(wx_i+b-y_i)^2$$

### Ordinary Least Squares

$$w=\frac{\sum_i(x_i-\bar x)(y_i-\bar y)}{\sum_i(x_i-\bar x)^2}$$

$$b=\bar y-w\bar x$$

### Batch Gradient Descent

$$dw=\frac2n\sum_i x_i(\hat y_i-y_i),\qquad db=\frac2n\sum_i(\hat y_i-y_i)$$

$$w\leftarrow w-\alpha dw,\qquad b\leftarrow b-\alpha db$$

See [Mathematical Documentation](docs/mathematics.md) for derivations, convergence and a worked example.

## Dataset and Preprocessing

| Property | Value |
|---|---|
| Dataset | California Housing |
| Observations | 20,640 |
| Available features | 8 |
| Selected feature | MedInc (units of $10,000) |
| Target | MedHouseVal (units of $100,000) |
| Training / testing | 16,512 / 4,128 |
| Random seed | 42 |

[Dataset reference](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html).

The pipeline inspects data quality, selects variables and creates an 80:20 split. OLS uses original feature values; GD uses standardised values. Training-only statistics are used for both training and testing transformations to prevent preprocessing leakage.

$$z=\frac{x-\mu_{train}}{\sigma_{train}}$$

## Implementation and Usage

Run examples from the algorithm directory after installing the repository dependencies.

```python
import numpy as np
from src import SimpleLinearRegression

X = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 5, 4, 5])

model = SimpleLinearRegression(method="ols")
model.fit(X, y)
print(model.predict([6, 7, 8]))  # [5.8 6.4 7.0]

gd = SimpleLinearRegression(method="gradient_descent", learning_rate=0.01,
                            n_iterations=10000, tolerance=1e-8)
gd.fit(X, y)
print(gd.weight_, gd.bias_, gd.converged_)
```

| Constructor parameter | Default | Description |
|---|---|---|
| method | ols | ols or gradient_descent |
| learning_rate | 0.01 | GD step size |
| n_iterations | 1000 | Maximum updates |
| tolerance | 1e-8 | Gradient norm threshold |

The model exposes `fit(X, y)`, `predict(X)`, `weight_`, `bias_`, `loss_history_`, `converged_` and `n_iterations_`. It supports one-dimensional or single-column inputs and validates invalid data. Feature scaling is external to the model.

## Evaluation Metrics

$$MAE=\frac1n\sum_i|y_i-\hat y_i|$$

$$MSE=\frac1n\sum_i(y_i-\hat y_i)^2,\qquad RMSE=\sqrt{MSE}$$

$$R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}$$

All four metrics are implemented using NumPy.

## Model Performance

### Learned Parameters

| Model | Weight | Bias | Converged | Iterations |
|---|---:|---:|---|---:|
| OLS | 0.419338 | 0.444597 | Yes | 0 |
| Gradient Descent | 0.419338 | 0.444597 | Yes | 986 |
| Scikit-learn | 0.419338 | 0.444597 | — | — |

GD coefficients are converted to original feature units. The fitted relationship is approximately $\hat y=0.419338x+0.444597$. A $10,000 increase in median income is associated with approximately $41,934 higher predicted median house value; this is not a causal estimate.

### Training and Testing Results

| Model | Split | MAE | MSE | RMSE | R² |
|---|---|---:|---:|---:|---:|
| OLS | Training | 0.624951 | 0.699145 | 0.836149 | 0.476993 |
| OLS | Testing | 0.629909 | 0.709116 | 0.842090 | 0.458859 |
| GD | Training | 0.624951 | 0.699145 | 0.836149 | 0.476993 |
| GD | Testing | 0.629909 | 0.709116 | 0.842090 | 0.458859 |
| Scikit-learn | Testing | 0.629909 | 0.709116 | 0.842090 | 0.458859 |
| Mean baseline | Testing | 0.906069 | 1.310696 | 1.144856 | -0.000219 |

Both models reduce testing MSE by approximately **45.90%** relative to the training-mean baseline. Testing MAE is **$62,990.87** and RMSE is **$84,209.01**. Testing R² is 0.458859, indicating that the single predictor accounts for approximately 45.89% of held-out target variation under the R² definition.

### Gradient Descent Convergence

| Property | Result |
|---|---:|
| Learning rate | 0.01 |
| Maximum iterations | 10,000 |
| Completed iterations | 986 |
| Tolerance | 1e-8 |
| Initial loss | 5.62974232 |
| Final loss | 0.69914472 |
| Loss reduction | 87.58% |

### Numerical Validation Against Scikit-learn

| Validation | OLS | GD |
|---|---:|---:|
| Absolute weight difference | 4.44e-16 | 9.36e-10 |
| Absolute bias difference | 1.78e-15 | 9.93e-10 |
| Mean absolute prediction difference | 6.20e-16 | 4.58e-09 |
| Maximum absolute prediction difference | 5.33e-15 | 1.50e-08 |
| Tolerance check | Passed | Passed |

All four custom metrics matched Scikit-learn with zero observed absolute difference. All benchmark validation checks passed in the reported local run.

### Runtime Benchmark

Three warm-up runs and 20 measured repetitions; times in milliseconds.

| Model | Mean fit | Median fit | Mean predict | Median predict |
|---|---:|---:|---:|---:|
| OLS | 0.046640 | 0.047083 | 0.004419 | 0.004396 |
| GD | 33.508708 | 33.555583 | 0.005335 | 0.005125 |
| Scikit-learn | 0.289258 | 0.290354 | 0.040442 | 0.041354 |

In this local experiment, OLS fitting was approximately 6.20 times as fast as Scikit-learn and 718 times as fast as GD, based on mean times. OLS prediction was approximately 9.15 times as fast as Scikit-learn. These are specialised single-feature microbenchmarks, excluding preprocessing and construction, not general performance claims.

## Visualisations

### Regression line
![Regression line](visualisations/01_regression_line.png)

### Convergence
![Loss convergence](visualisations/05_loss_convergence.png)

### Reference comparison
![Scikit-learn comparison](visualisations/09_sklearn_comparison.png)

### Runtime
![Runtime benchmark](visualisations/10_runtime_benchmark.png)

Additional diagnostic figures are available in [visualisations/](visualisations/).

## Computational Complexity

| Operation | OLS | GD |
|---|---|---|
| Training | $O(n)$ | $O(kn)$ |
| Prediction | $O(m)$ | $O(m)$ |
| Auxiliary training space | $O(n)$ | $O(n+k)$ |

Here n is training size, m is prediction size and k is iteration count. GD stores its loss history.

## Running the Project

```bash
git clone https://github.com/n7kadda/Machine-Learning-from-Scratch.git
cd Machine-Learning-from-Scratch
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cd 01_simple_linear_regression
python -m src.data_preparation
python train.py
python visualize.py
python benchmark.py
```

Windows PowerShell activation: `.venv\Scripts\Activate.ps1`. Internet access is needed for the first dataset download.

[Complete Jupyter Notebook](notebooks/simple_linear_regression.ipynb) — launch using `jupyter notebook`.

## Project Structure

```text
01_simple_linear_regression/
├── src/
│   ├── __init__.py
│   ├── linear_regression.py
│   ├── metrics.py
│   ├── data_preparation.py
│   └── visualizations.py
├── data/
├── notebooks/
├── visualisations/
├── docs/mathematics.md
├── train.py
├── visualize.py
├── benchmark.py
└── README.md
```

## Limitations

- Only one predictor and a linear functional form are supported.
- Influential observations can affect the fit; GD depends on scaling and learning rate.
- Constant features are rejected because the slope is not uniquely identifiable.
- California Housing represents historical census block groups, not individual transactions, and the target is capped.
- Random splitting does not account for spatial dependence.
- Runtime depends on hardware and software; numerical agreement on this dataset is not exhaustive validation.

## Author and License

**Nikunj Mahida** — [GitHub](https://github.com/n7kadda). [MIT License](../LICENSE).

[Return to repository](../README.md)
