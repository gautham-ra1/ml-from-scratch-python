import numpy as np


class LinearRegression:
    """
    Linear Regression implemented from scratch using NumPy.

    Day 1 Scope:
        - Class setup (__init__)
        - Forward pass (predict): y_hat = X @ weights + bias
        - Loss function (mse_loss): Mean Squared Error
    """

    def __init__(self, learning_rate: float = 0.01, n_iterations: int = 1000):
        # Hyperparameters (settings chosen before training)
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations

        # Model parameters (learned during training in Day 2)
        self.weights = None
        self.bias = 0.0

        # Track loss at each iteration so we can plot the loss curve in Day 3
        self.loss_history = []

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Compute predictions for input features X using:
            y_pred = X @ weights + bias

        Parameters:
            X: NumPy array of shape (n_samples, n_features)

        Returns:
            y_pred: NumPy array of shape (n_samples,)
        """
        if self.weights is None:
            raise ValueError("Model weights are not initialized yet.")

        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            # Reshape 1D input [x1, x2, ...] into 2D column [[x1], [x2], ...]
            X = X.reshape(-1, 1)

        return np.dot(X, self.weights) + self.bias

    def mse_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Compute Mean Squared Error (MSE):
            MSE = (1 / n) * sum((y_true - y_pred) ** 2)

        Lower MSE means our predictions are closer to the actual values.
        """
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        return float(np.mean((y_true - y_pred) ** 2))

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Train the model using Gradient Descent.
        (To be implemented on Day 2!)
        """
        raise NotImplementedError("Day 2 task: implement Gradient Descent in fit().")


if __name__ == "__main__":
    # --- Day 1 Quick Sanity Check ---
    # Suppose the true hidden rule is: y = 2 * x + 1
    X_sample = np.array([[1], [2], [3], [4], [5]], dtype=float)
    y_true = np.array([3, 5, 7, 9, 11], dtype=float)

    model = LinearRegression()

    # Test 1: Bad initial guess (weight = 0, bias = 0)
    model.weights = np.array([0.0])
    model.bias = 0.0
    bad_preds = model.predict(X_sample)
    bad_loss = model.mse_loss(y_true, bad_preds)

    print("=== Test 1: Initial Guess (w=0, b=0) ===")
    print("Actual y:   ", y_true)
    print("Predicted y:", bad_preds)
    print(f"MSE Loss:    {bad_loss:.4f}\n")

    # Test 2: Better guess (weight = 1.5, bias = 0.5)
    model.weights = np.array([1.5])
    model.bias = 0.5
    better_preds = model.predict(X_sample)
    better_loss = model.mse_loss(y_true, better_preds)

    print("=== Test 2: Better Guess (w=1.5, b=0.5) ===")
    print("Actual y:   ", y_true)
    print("Predicted y:", better_preds)
    print(f"MSE Loss:    {better_loss:.4f}\n")

    # Test 3: Exact rule (weight = 2.0, bias = 1.0)
    model.weights = np.array([2.0])
    model.bias = 1.0
    perfect_preds = model.predict(X_sample)
    perfect_loss = model.mse_loss(y_true, perfect_preds)

    print("=== Test 3: Perfect Line (w=2.0, b=1.0) ===")
    print("Actual y:   ", y_true)
    print("Predicted y:", perfect_preds)
    print(f"MSE Loss:    {perfect_loss:.4f}")
