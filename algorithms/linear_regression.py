import numpy as np


class LinearRegression:
    """
    Linear Regression implemented from scratch using NumPy.

    Day 1: Class setup (__init__), forward pass (predict), MSE loss (mse_loss)
    Day 2: Gradient Descent training loop (fit) + loss history tracking
    Day 3: MSE loss curve plotting (plot_loss_curve)
    """

    def __init__(self, learning_rate: float = 0.01, n_iterations: int = 1000):
        # Hyperparameters (settings chosen before training)
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations

        # Model parameters (learned during training in fit())
        self.weights = None
        self.bias = 0.0

        # Track MSE loss at each iteration so we can plot the loss curve in Day 3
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
        Train the model using Batch Gradient Descent.

        At each iteration:
            1. Predict y_pred = X @ weights + bias
            2. Compute MSE loss and save it to self.loss_history
            3. Compute gradients of MSE with respect to weights (dw) and bias (db):
                   dw = (2 / n) * X.T @ (y_pred - y)
                   db = (2 / n) * sum(y_pred - y)
            4. Take a downhill step:
                   weights = weights - learning_rate * dw
                   bias    = bias    - learning_rate * db

        Parameters:
            X: Training features of shape (n_samples, n_features) or (n_samples,)
            y: Target values of shape (n_samples,)

        Returns:
            self (matches scikit-learn convention)
        """
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        y = np.asarray(y, dtype=float).ravel()
        n_samples, n_features = X.shape

        # Start with all weights and bias at 0
        self.weights = np.zeros(n_features, dtype=float)
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.n_iterations):
            # 1. Forward pass
            y_pred = np.dot(X, self.weights) + self.bias

            # 2. Record current MSE loss
            loss = self.mse_loss(y, y_pred)
            self.loss_history.append(loss)

            # 3. Compute gradients
            errors = y_pred - y
            dw = (2.0 / n_samples) * np.dot(X.T, errors)
            db = (2.0 / n_samples) * np.sum(errors)

            # 4. Update parameters in the opposite direction of the gradient
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

        return self

    def plot_loss_curve(self, save_path: str | None = None):
        """
        Plot the MSE loss over training iterations.

        Parameters:
            save_path: Optional file path to save the plot image (e.g. "plots/loss.png").
                       If None, displays the plot interactively.
        """
        if not self.loss_history:
            raise ValueError("No loss history found. Call fit() before plotting.")

        import matplotlib.pyplot as plt

        plt.figure(figsize=(8, 5))
        plt.plot(self.loss_history)
        plt.title("Linear Regression - MSE Loss Curve")
        plt.xlabel("Iteration")
        plt.ylabel("MSE Loss")
        plt.grid(True)

        if save_path is not None:
            plt.savefig(save_path, dpi=150)
            plt.close()
        else:
            plt.show()


if __name__ == "__main__":
    # --- Day 2 Demo 1: Clean line (y = 2x + 1) ---
    X_clean = np.array([[1], [2], [3], [4], [5]], dtype=float)
    y_clean = np.array([3, 5, 7, 9, 11], dtype=float)

    model = LinearRegression(learning_rate=0.05, n_iterations=1000)
    model.fit(X_clean, y_clean)

    print("=== Demo 1: Clean Data (True rule: y = 2.0 * x + 1.0) ===")
    print(f"Learned weight: {model.weights[0]:.4f}")
    print(f"Learned bias:   {model.bias:.4f}")
    print(f"Initial MSE:    {model.loss_history[0]:.4f}")
    print(f"Final MSE:      {model.loss_history[-1]:.8f}")
    print(f"Prediction for x=6 (expected 13.0): {model.predict([6])[0]:.4f}\n")

    # --- Day 2 Demo 2: Noisy synthetic data (y = 3.5x - 2.0 + noise) ---
    rng = np.random.default_rng(42)
    X_noisy = rng.uniform(0, 10, size=(100, 1))
    noise = rng.normal(0, 1.5, size=100)
    y_noisy = 3.5 * X_noisy.ravel() - 2.0 + noise

    noisy_model = LinearRegression(learning_rate=0.01, n_iterations=1000)
    noisy_model.fit(X_noisy, y_noisy)

    print("=== Demo 2: Noisy Data (True rule: y = 3.5 * x - 2.0 + noise) ===")
    print(f"Learned weight: {noisy_model.weights[0]:.4f}")
    print(f"Learned bias:   {noisy_model.bias:.4f}")
    print(f"Initial MSE:    {noisy_model.loss_history[0]:.4f}")
    print(f"Final MSE:      {noisy_model.loss_history[-1]:.4f}")
