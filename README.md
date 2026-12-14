# Machine Learning from Scratch

A comprehensive collection of machine learning algorithms implemented from scratch using Python and NumPy.

## Overview
# Machine Learning from Scratch

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy) ![License](https://img.shields.io/badge/License-MIT-green)

A collection of fundamental machine learning algorithms implemented from scratch using Python and NumPy, focusing on mathematical understanding, optimisation, practical applications and independent numerical validation.

## Algorithm Index

| No. | Algorithm | Category | Status |
|---|---|---|---|
| 01 | [Simple Linear Regression](01_simple_linear_regression/) | Regression | Completed |
| 02 | Multiple Linear Regression | Regression | Planned |
| 03 | Polynomial Regression | Regression | Planned |
| 04 | Logistic Regression | Classification | Planned |
| 05 | K-Nearest Neighbours | Supervised Learning | Planned |
| 06 | Naive Bayes | Classification | Planned |
| 07 | Decision Tree | Supervised Learning | Planned |
| 08 | Random Forest | Ensemble Learning | Planned |
| 09 | Support Vector Machine | Supervised Learning | Planned |
| 10 | K-Means Clustering | Unsupervised Learning | Planned |
| 11 | Principal Component Analysis | Dimensionality Reduction | Planned |
| 12 | Neural Network | Deep Learning | Planned |

## Featured Implementation

### Simple Linear Regression

Ordinary Least Squares and Batch Gradient Descent applied to California Housing data. Both implementations agree with Scikit-learn within numerical tolerances.

![Regression line](01_simple_linear_regression/visualisations/01_regression_line.png)

[Implementation](01_simple_linear_regression/) · [Mathematics](01_simple_linear_regression/docs/mathematics.md) · [Notebook](01_simple_linear_regression/notebooks/simple_linear_regression.ipynb)

## Implementation Philosophy

Core algorithms and evaluation metrics are implemented independently using Python and NumPy. Scikit-learn is reserved for dataset access, splitting and reference validation. Each project includes mathematical derivations, exploratory analysis, training, evaluation, visualisations, benchmarking and documentation. The implementations prioritise educational clarity rather than replacing production libraries.

## Getting Started

```bash
git clone https://github.com/n7kadda/Machine-Learning-from-Scratch.git
cd Machine-Learning-from-Scratch
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cd 01_simple_linear_regression
python train.py
python visualize.py
python benchmark.py
```

On Windows PowerShell, activate using `.venv\Scripts\Activate.ps1`. The first dataset download requires internet access.

## Repository Structure

```text
Machine-Learning-from-Scratch/
├── 01_simple_linear_regression/
│   ├── src/
│   ├── data/
│   ├── notebooks/
│   ├── visualisations/
│   ├── docs/
│   ├── train.py
│   ├── visualize.py
│   ├── benchmark.py
│   └── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Technology Stack

Python, NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, Jupyter Notebook, Git and GitHub.

## Author

**Nikunj Mahida** — [GitHub](https://github.com/n7kadda)

## License

[MIT License](LICENSE).

---
Understanding machine learning, one algorithm at a time.

This repository explores the mathematical foundations, implementation details, and practical applications of fundamental machine learning algorithms without relying on prebuilt machine learning models for core implementations.

## Objectives

- Understand the mathematics behind machine learning algorithms.
- Implement algorithms from scratch using Python and NumPy.
- Develop clean, modular, and reusable implementations.
- Evaluate models using appropriate performance metrics.
- Compare implementations with industry-standard libraries.
- Ensure correctness through automated testing.

## Algorithms

| No. | Algorithm | Category | Status |
|---|---|---|---|
| 01 | [Simple Linear Regression](./01_simple_linear_regression/) | Regression | In Progress |

## Technologies

Python, NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, Jupyter Notebook, and Pytest.

## Implementation Philosophy

All core machine learning algorithms are implemented from scratch. Scikit-learn is used only for dataset utilities, benchmarking, and validation.

## Author

**Nikunj Mahida**

GitHub: [n7kadda](https://github.com/n7kadda)

## License

This repository is licensed under the MIT License.