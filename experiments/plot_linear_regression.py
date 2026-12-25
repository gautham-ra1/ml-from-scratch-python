import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Allow importing from the project root (algorithms/)
sys.path.append(str(Path(__file__).resolve().parent.parent))
from algorithms.linear_regression import LinearRegression


def main():
    # Make sure the plots/ folder exists
    os.makedirs("plots", exist_ok=True)

    # 1. Generate synthetic noisy data: y = 3.5 * x - 2.0 + noise
    rng = np.random.default_rng(42)
    X = rng.uniform(0, 10, size=(100, 1))
    noise = rng.normal(0, 1.5, size=100)
    y = 3.5 * X.ravel() - 2.0 + noise

    # 2. Create and train our LinearRegression model
    model = LinearRegression(learning_rate=0.01, n_iterations=1000)
    model.fit(X, y)

    # 3. Print the learned weight, bias, and final MSE loss
    print(f"Learned weight: {model.weights[0]:.4f}")
    print(f"Learned bias:   {model.bias:.4f}")
    print(f"Final MSE loss: {model.loss_history[-1]:.4f}")

    # 4. Plot and save the MSE Loss Curve using model.plot_loss_curve()
    model.plot_loss_curve(save_path="plots/linear_regression_loss_curve.png")

    # 5. Plot the scatter points (X, y) AND the fitted regression line
    x_line = np.linspace(0, 10, 100).reshape(-1, 1)
    y_line = model.predict(x_line)

    plt.figure(figsize=(8, 5))
    plt.scatter(X, y, alpha=0.7, label="Data points")
    plt.plot(x_line, y_line, color="red", linewidth=2, label="Fitted line")
    plt.title("Linear Regression - Fitted Line")
    plt.xlabel("X")
    plt.ylabel("y")
    plt.legend()
    plt.grid(True)
    plt.savefig("plots/linear_regression_fit.png", dpi=150)
    plt.close()

    print("Done! Saved plots to plots/linear_regression_loss_curve.png and plots/linear_regression_fit.png")


if __name__ == "__main__":
    main()
