import argparse
import os

# Keep matplotlib writable in sandboxed environments.
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".matplotlib"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def design_matrix(x: np.ndarray, degree: int) -> np.ndarray:
    return np.vander(x, N=degree + 1, increasing=True)


def posterior_parameters(phi: np.ndarray, y: np.ndarray, alpha: float, beta: float):
    s_inv = alpha * np.eye(phi.shape[1]) + beta * phi.T @ phi
    s_n = np.linalg.inv(s_inv)
    m_n = beta * s_n @ phi.T @ y
    return m_n, s_n


def predictive_distribution(phi_star: np.ndarray, m_n: np.ndarray, s_n: np.ndarray, beta: float):
    mean = phi_star @ m_n
    variance = (1.0 / beta) + np.sum((phi_star @ s_n) * phi_star, axis=1)
    return mean, variance


def generate_data(n_points: int, noise_std: float, seed: int):
    rng = np.random.default_rng(seed)
    x = np.linspace(-3, 3, n_points)
    y_true = 0.5 + 1.3 * x - 0.35 * x**2
    y = y_true + rng.normal(0.0, noise_std, size=n_points)
    return x, y, y_true


def plot_results(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_plot: np.ndarray,
    y_true_plot: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    output_path: str,
):
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(x_train, y_train, color="#0b3c5d", s=50, label="Observed data", zorder=3)
    ax.plot(x_plot, y_true_plot, color="#d95f02", linestyle="--", linewidth=2, label="True function")
    ax.plot(x_plot, mean, color="#1b9e77", linewidth=2.5, label="Predictive mean")
    ax.fill_between(
        x_plot,
        mean - 2 * std,
        mean + 2 * std,
        color="#66a61e",
        alpha=0.25,
        label="95% predictive interval",
    )

    ax.set_title("Bayesian Linear Regression")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Demonstration of Bayesian Linear Regression.")
    parser.add_argument("--degree", type=int, default=2, help="Polynomial degree for the basis expansion.")
    parser.add_argument("--alpha", type=float, default=2.0, help="Prior precision.")
    parser.add_argument("--beta", type=float, default=4.0, help="Noise precision.")
    parser.add_argument("--points", type=int, default=20, help="Number of training points.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    parser.add_argument(
        "--output",
        type=str,
        default="bayesian_regression_demo.png",
        help="Path to save the visualization.",
    )
    args = parser.parse_args()

    noise_std = np.sqrt(1.0 / args.beta)
    x_train, y_train, _ = generate_data(args.points, noise_std=noise_std, seed=args.seed)

    phi = design_matrix(x_train, args.degree)
    m_n, s_n = posterior_parameters(phi, y_train, alpha=args.alpha, beta=args.beta)

    x_plot = np.linspace(-4, 4, 300)
    phi_star = design_matrix(x_plot, args.degree)
    mean, variance = predictive_distribution(phi_star, m_n, s_n, beta=args.beta)
    std = np.sqrt(variance)
    y_true_plot = 0.5 + 1.3 * x_plot - 0.35 * x_plot**2

    plot_results(x_train, y_train, x_plot, y_true_plot, mean, std, args.output)

    print("Posterior mean m_N:")
    print(np.array2string(m_n, precision=4))
    print("\nPosterior covariance S_N:")
    print(np.array2string(s_n, precision=4))
    print(f"\nSaved plot to {args.output}")


if __name__ == "__main__":
    main()
