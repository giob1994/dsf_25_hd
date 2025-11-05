import os
import argparse
import numpy as np
from sklearn import linear_model
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--n_simulations', type=int, default=1000, help='Number of simulations to run')
parser.add_argument('--n_sample', type=int, default=200, help='Number of samples per simulation')
parser.add_argument('--d', type=int, default=100, help='Number of regressors')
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

def fit_linear_regression(X, Y):
    """Fit a linear regression model."""
    beta_hat = np.linalg.inv(X.T.dot(X)).dot(X.T).dot(Y)
    return beta_hat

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

def fit_lasso_regression(X, Y, lambda_: np.ndarray):
    """Fit a lasso regression model."""
    d = X.shape[1]
    beta_hat = np.zeros((d, len(lambda_)))
    for i, lambda_val in enumerate(lambda_):
        lasso = linear_model.Lasso(alpha=lambda_val, fit_intercept=False, max_iter=10000)
        lasso.fit(X, Y.ravel())
        beta_hat[:, i] = lasso.coef_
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
    beta_ls_hats = []
    beta_ridge_hats = []
    beta_lasso_hats = []

    for i in range(n_simulations):
        seed_i = None if seed is None else seed + 99*(i-1)
        X, Y = generate_data(n_sample, beta, x_std, noise_std, seed=seed_i)

        # Run regressions
        beta_ls_hat = fit_linear_regression(X, Y)
        beta_ridge_hat = fit_ridge_regression(X, Y, lambda_)
        beta_lasso_hat = fit_lasso_regression(X, Y, lambda_)

        beta_ls_hats.append(beta_ls_hat)
        beta_ridge_hats.append(beta_ridge_hat)
        beta_lasso_hats.append(beta_lasso_hat)

        # Print progress
        if i == 0 or (i+1) % 50 == 0:
            print(f"Completed {i+1} / {n_simulations} simulations.")

    return np.array(beta_ls_hats), np.array(beta_ridge_hats), np.array(beta_lasso_hats)

if __name__ == "__main__":
    n_simulations = args.n_simulations
    n_sample = args.n_sample
    d = args.d
    x_std = args.x_std
    noise_std = args.noise_std
    seed = args.seed

    if seed is None:
        print("Warning: No seed provided. Results may not be reproducible.")

    # Define sparse beta coefficient
    min_nonsparse = max(1, d // 100)
    beta = np.zeros(d)
    beta[:min_nonsparse] = 1.0

    # Define lambda values for penalized regression
    lambda_ = np.logspace(-3, 2, 100)

    # Run simulation
    beta_ls_hat, beta_ridge_hat, beta_lasso_hat = simulate(
        n_simulations=n_simulations,
        n_sample=n_sample,
        beta=beta,
        lambda_=lambda_,
        x_std=x_std,
        noise_std=noise_std,
        seed=seed
    )

    # Compute error from true beta
    beta_ls_hat_error_norm = np.linalg.norm(beta_ls_hat - beta.reshape(1, -1, 1), axis=1)
    beta_ridge_hat_error_norm = np.linalg.norm(beta_ridge_hat - beta.reshape(1, -1, 1), axis=1)
    beta_lasso_hat_error_norm = np.linalg.norm(beta_lasso_hat - beta.reshape(1, -1, 1), axis=1)
    
    # Reshape least squares error for plotting
    beta_ls_hat_error_norm = np.repeat(beta_ls_hat_error_norm, len(lambda_), axis=1)

    """Compare least squares, ridge, and lasso regression results."""
    plt.semilogx(lambda_, np.mean(beta_ls_hat_error_norm, axis=0).T, label='Mean Error (LS)', color='C0')
    plt.fill_between(lambda_, 
                     np.quantile(beta_ls_hat_error_norm, 0.05, axis=0).T, 
                     np.quantile(beta_ls_hat_error_norm, 0.95, axis=0).T, 
                     color='C0', alpha=0.2)
    plt.semilogx(lambda_, np.mean(beta_ridge_hat_error_norm, axis=0).T, label='Mean Error (Ridge)', color='C2')
    plt.fill_between(lambda_, 
                     np.quantile(beta_ridge_hat_error_norm, 0.05, axis=0).T, 
                     np.quantile(beta_ridge_hat_error_norm, 0.95, axis=0).T, 
                     color='C2', alpha=0.2)
    plt.semilogx(lambda_, np.mean(beta_lasso_hat_error_norm, axis=0).T, label='Mean Error (Lasso)', color='C3')
    plt.fill_between(lambda_, 
                     np.quantile(beta_lasso_hat_error_norm, 0.05, axis=0).T, 
                     np.quantile(beta_lasso_hat_error_norm, 0.95, axis=0).T, 
                     color='C3', alpha=0.2)
    plt.xscale("log")
    plt.title(f"Regression Error ~ n = {n_sample}, d = {d}")
    plt.xlabel("Regularization strength ($\\lambda$)")
    plt.ylabel("Error norm")
    plt.legend()
    plt.rc('axes', axisbelow=True)
    plt.grid(axis='x')
    if args.save_plot:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        plots_dir = os.path.join(script_dir, 'plots')
        os.makedirs(plots_dir, exist_ok=True)
        plt.savefig(os.path.join(plots_dir, f'plt_compare_ls_ridge_lasso_reg__n={n_sample}_d={d}.pdf'))
    plt.show()