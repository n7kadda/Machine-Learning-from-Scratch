import numpy as np


class SimpleLinearRegression:
    """Simple Linear Regression with OLS and Batch Gradient Descent.

    Parameters
    ----------
    method : str, default="ols"
        Training method: "ols" or "gradient_descent".

    learning_rate : float, default=0.01
        Step size used during gradient descent.

    n_iterations : int, default=1000
        Maximum number of gradient descent iterations.

    tolerance : float, default=1e-8
        Gradient norm threshold for early convergence.

    Attributes
    ----------
    weight_ : float or None
        Learned regression slope.

    bias_ : float or None
        Learned regression intercept.

    loss_history_ : list of float
        Training MSE values.

    n_iterations_ : int
        Number of gradient descent updates performed.

    converged_ : bool
        Whether the optimisation reached its convergence criterion.
    """

    def __init__(
        self,
        method: str = "ols",
        learning_rate: float = 0.01,
        n_iterations: int = 1000,
        tolerance: float = 1e-8,
    ) -> None:

        if method not in ("ols", "gradient_descent"):
            raise ValueError(
                "method must be 'ols' or 'gradient_descent'."
            )

        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite.")

        if (
            isinstance(n_iterations, bool)
            or not isinstance(n_iterations, (int, np.integer))
            or n_iterations <= 0
        ):
            raise ValueError("n_iterations must be a positive integer.")

        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be non-negative and finite.")

        self.method = method
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.tolerance = tolerance

        self._reset_state()

    def _reset_state(self) -> None:
        """Reset all learned model attributes."""

        self.weight_ = None
        self.bias_ = None
        self.loss_history_ = []
        self.n_iterations_ = 0
        self.converged_ = False

    @staticmethod
    def _validate_vector(values, name: str) -> np.ndarray:
        """Convert input into a valid one-dimensional numeric array."""

        array = np.asarray(values, dtype=float)

        # Accept a one-column feature matrix.
        if array.ndim == 2 and array.shape[1] == 1:
            array = array[:, 0]

        if array.ndim != 1:
            raise ValueError(
                f"{name} must be one-dimensional or have one column."
            )

        if array.size == 0:
            raise ValueError(f"{name} cannot be empty.")

        if not np.all(np.isfinite(array)):
            raise ValueError(
                f"{name} must contain only finite numeric values."
            )

        return array

    def _validate_training_data(
        self, X, y
    ) -> tuple[np.ndarray, np.ndarray]:
        """Validate feature and target arrays."""

        X = self._validate_vector(X, "X")
        y = self._validate_vector(y, "y")

        if X.size != y.size:
            raise ValueError(
                "X and y must contain the same number of observations."
            )

        if X.size < 2:
            raise ValueError(
                "At least two observations are required."
            )

        if np.all(X == X[0]):
            raise ValueError(
                "X must have non-zero variance."
            )

        return X, y

    @staticmethod
    def _calculate_loss(
        y: np.ndarray, y_pred: np.ndarray
    ) -> float:
        """Calculate Mean Squared Error."""

        return float(np.mean((y - y_pred) ** 2))

    def _fit_ols(
        self, X: np.ndarray, y: np.ndarray
    ) -> None:
        """Fit the model using Ordinary Least Squares."""

        x_mean = np.mean(X)
        y_mean = np.mean(y)

        x_deviation = X - x_mean
        y_deviation = y - y_mean

        numerator = np.sum(x_deviation * y_deviation)
        denominator = np.sum(x_deviation ** 2)

        if denominator == 0 or not np.isfinite(denominator):
            raise FloatingPointError(
                "Cannot calculate a stable OLS solution."
            )

        weight = float(numerator / denominator)
        bias = float(y_mean - weight * x_mean)

        y_pred = weight * X + bias
        loss = self._calculate_loss(y, y_pred)

        if not np.all(np.isfinite([weight, bias, loss])):
            raise FloatingPointError(
                "OLS produced non-finite model parameters or loss."
            )

        self.weight_ = weight
        self.bias_ = bias
        self.loss_history_ = [loss]
        self.converged_ = True

    def _fit_gradient_descent(
        self, X: np.ndarray, y: np.ndarray
    ) -> None:
        """Fit the model using Batch Gradient Descent."""

        n_samples = X.size

        # Initialise trainable parameters.
        weight = 0.0
        bias = 0.0

        # Record the loss before any parameter updates.
        initial_loss = self._calculate_loss(y, weight * X + bias)

        if not np.isfinite(initial_loss):
            raise FloatingPointError("Initial loss is not finite.")

        loss_history = [initial_loss]
        converged = False
        updates = 0

        for _ in range(self.n_iterations):

            # Step 1: Generate predictions.
            y_pred = weight * X + bias

            # Step 2: Calculate prediction errors.
            error = y_pred - y

            # Step 3: Calculate gradients.
            dw = (2 / n_samples) * np.sum(X * error)
            db = (2 / n_samples) * np.sum(error)

            gradient_norm = np.hypot(dw, db)

            if not np.isfinite(gradient_norm):
                raise FloatingPointError(
                    "Gradient descent diverged. "
                    "Reduce the learning rate or scale the features."
                )

            # Step 4: Check for convergence.
            if gradient_norm <= self.tolerance:
                converged = True
                break

            # Step 5: Update both parameters.
            weight -= self.learning_rate * dw
            bias -= self.learning_rate * db

            # Step 6: Calculate the updated loss.
            updated_predictions = weight * X + bias
            loss = self._calculate_loss(y, updated_predictions)

            if not np.all(np.isfinite([weight, bias, loss])):
                raise FloatingPointError(
                    "Gradient descent diverged. "
                    "Reduce the learning rate or scale the features."
                )

            # Step 7: Store training history.
            loss_history.append(loss)
            updates += 1

        # Check convergence at the final parameter values.
        final_error = weight * X + bias - y
        final_dw = (2 / n_samples) * np.sum(X * final_error)
        final_db = (2 / n_samples) * np.sum(final_error)

        final_gradient_norm = np.hypot(final_dw, final_db)

        if not np.isfinite(final_gradient_norm):
            raise FloatingPointError(
                "Final gradient is not finite."
            )

        converged = (
            converged or final_gradient_norm <= self.tolerance
        )

        self.weight_ = float(weight)
        self.bias_ = float(bias)
        self.loss_history_ = loss_history
        self.n_iterations_ = updates
        self.converged_ = bool(converged)

    def fit(self, X, y) -> "SimpleLinearRegression":
        """Train the regression model.

        Parameters
        ----------
        X : array-like
            Single input feature.

        y : array-like
            Continuous target values.

        Returns
        -------
        SimpleLinearRegression
            The trained model instance.
        """

        self._reset_state()

        X, y = self._validate_training_data(X, y)

        if self.method == "ols":
            self._fit_ols(X, y)
        else:
            self._fit_gradient_descent(X, y)

        return self

    def predict(self, X) -> np.ndarray:
        """Predict continuous target values.

        Parameters
        ----------
        X : array-like
            Input feature values.

        Returns
        -------
        np.ndarray
            Predicted target values.
        """

        if self.weight_ is None or self.bias_ is None:
            raise RuntimeError(
                "Model is not fitted. Call fit() before predict()."
            )

        X = self._validate_vector(X, "X")

        predictions = self.weight_ * X + self.bias_

        if not np.all(np.isfinite(predictions)):
            raise FloatingPointError(
                "Prediction produced non-finite values."
            )

        return predictions
