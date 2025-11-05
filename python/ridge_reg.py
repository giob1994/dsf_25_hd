import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--n_simulations', type=int, default=1000, help='Number of simulations to run')
parser.add_argument('--n_sample', type=int, default=100, help='Number of samples per simulation')
parser.add_argument('--d', type=int, default=50, help='Number of regressors')
parser.add_argument('--x_std', type=float, default=1.0, help='Standard deviation of X')
parser.add_argument('--noise_std', type=float, default=1.0, help='Standard deviation of noise')
parser.add_argument('--seed', type=int, default=1234, help='Random seed for reproducibility')
parser.add_argument('--save_plot', type=int, default=0, help='Save plot flag (1: save, 0: do not save)')
args = parser.parse_args()

def generate_data(n_sample=10, beta=np.ones((2,)), x_std=1., noise_std=1., seed=None):
    """Generate synthetic linear data with noise."""
    if seed is not None:
        np.random.seed(seed)
    else:        
        np.random.seed()

    d = beta.shape[0]
    X = np.random.normal(0, x_std, (n_sample, d))
    Y = X.dot(beta.reshape(-1, 1)) + np.random.normal(0, noise_std, (n_sample, 1))
    return X, Y

def fit_ridge_regression(X, Y, lambda_: np.ndarray):
    """Fit a ridge regression model."""
    n = X.shape[0]
    d = X.shape[1]
    # NOTE: first perform SVD of X.T.dot(X) to allow for
    #       multiple computations with different lambda values
    U, S, Vt = np.linalg.svd(X.T.dot(X) / n)
    XY = X.T.dot(Y) / n
    beta_hat = np.zeros((d, len(lambda_)))
    for i, lambda_val in enumerate(lambda_):
        S_inv = 1 / (S + lambda_val)
        beta_hat[:, i] = Vt.T.dot(S_inv * U.T).dot(XY).squeeze()
    return beta_hat

def simulate(
    n_simulations=1000, 
    n_sample=10, 
    beta=np.ones((2,)), 
    lambda_=np.array([.0]), 
    x_std=1., 
    noise_std=1., 
    seed=None
):
    """Simulate multiple datasets and linear regression fits."""
    beta_hats = []
    for i in range(n_simulations):
        seed_i = None if seed is None else seed + 99*(i-1)
        X, Y = generate_data(n_sample, beta, x_std, noise_std, seed=seed_i)
        # Run regression
        beta_ridge_hat = fit_ridge_regression(X, Y, lambda_)
        beta_hats.append(beta_ridge_hat)
    return np.array(beta_hats)

if __name__ == "__main__":
    n_simulations = args.n_simulations
    n_sample = args.n_sample
    d = args.d
    x_std = args.x_std
    noise_std = args.noise_std
    seed = args.seed

    if seed is None:
        print("Warning: No seed provided. Results may not be reproducible.")

    # Define beta coefficient
    beta = np.linspace(-1, 1, d)

    # Define lambda values for ridge regression
    lambda_ = np.logspace(-3, 2, 100)

    # Run simulation
    beta_hats = simulate(
        n_simulations=n_simulations,
        n_sample=n_sample,
        beta=beta,
        lambda_=lambda_,
        x_std=x_std,
        noise_std=noise_std,
        seed=seed
    )

    # Plot first ridge regression coefficient path
    for j in range(d):
        plt.semilogx(lambda_, beta_hats[0, j, :], color='C1')
        plt.axhline(beta[j], color='C1', linestyle='--', linewidth=0.8, alpha=0.7)
    plt.xscale("log")
    plt.axhline(0, color='black', linestyle='--', linewidth=0.8)
    plt.title(f"Ridge Regression Coefficient Path ~ n = {n_sample}, d = {d}")
    plt.xlabel("Regularization strength ($\\lambda$)")
    plt.ylabel("Coefficient value")
    plt.rc('axes', axisbelow=True)
    plt.grid(axis='x')
    if args.save_plot:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        plots_dir = os.path.join(script_dir, 'plots')
        os.makedirs(plots_dir, exist_ok=True)
        plt.savefig(os.path.join(plots_dir, f'plt_ridge_reg_path__d={d}.pdf'))
    plt.show()

    # Compute error from true beta
    beta_hat_error_norm = np.linalg.norm(beta_hats - beta.reshape(1, -1, 1), axis=1)

    """Plot ridge regression error"""
    plt.semilogx(lambda_, np.mean(beta_hat_error_norm, axis=0).T, label='Mean Error', color='C0')
    plt.fill_between(lambda_, 
                     np.quantile(beta_hat_error_norm, 0.05, axis=0).T, 
                     np.quantile(beta_hat_error_norm, 0.95, axis=0).T, 
                     color='C0', alpha=0.2, label='90% Interval')
    plt.xscale("log")
    plt.title(f"Ridge Regression Error $||\\beta - \\hat{{\\beta}}^{{RR}}_n(\\lambda)||_2$ ~ n = {n_sample}, d = {d}")
    plt.xlabel("Regularization strength ($\\lambda$)")
    plt.ylabel("Error norm")
    plt.legend()
    plt.rc('axes', axisbelow=True)
    plt.grid(axis='x')
    if args.save_plot:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        plots_dir = os.path.join(script_dir, 'plots')
        os.makedirs(plots_dir, exist_ok=True)
        plt.savefig(os.path.join(plots_dir, f'plt_ridge_reg__n={n_sample}_d={d}.pdf'))
    plt.show()