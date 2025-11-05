import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--n_simulations', type=int, default=1000, help='Number of simulations to run')
parser.add_argument('--n_sample', type=int, default=200, help='Number of samples per simulation')
parser.add_argument('--d', type=int, default=50, help='Number of regressors')
parser.add_argument('--k', type=int, default=10, help='Number of factors')
parser.add_argument('--F_std', type=float, default=1.0, help='Standard deviation of factors')
parser.add_argument('--eta_std', type=float, default=0.1, help='Standard deviation of eta')
parser.add_argument('--noise_std', type=float, default=0.1, help='Standard deviation of noise')
parser.add_argument('--seed', type=int, default=1234, help='Random seed for reproducibility')
parser.add_argument('--save_plot', type=int, default=0, help='Save plot flag (1: save, 0: do not save)')
args = parser.parse_args()

def generate_factor_model_data(
    n_sample=10, 
    beta=np.ones((1,)), 
    gamma=np.ones((10, 1)),
    F_std=1.,
    eta_std=0.3, 
    noise_std=1., 
    seed=None
):
    """Generate synthetic linear data with noise."""
    if seed is not None:
        np.random.seed(seed)
    else:        
        np.random.seed()

    d = gamma.shape[0]
    k = gamma.shape[1]

    # Generate factors
    F = F_std * np.random.randn(n_sample, k)

    # Generate noise
    eta = eta_std * np.random.randn(n_sample, d)
    noise = noise_std * np.random.randn(n_sample, 1)

    # Generate data
    X = F.dot(gamma.T) + eta
    Y = F.dot(beta.reshape(-1, 1)) + noise
    return F, X, Y

def fit_pc_regression(X, Y, K: np.ndarray):
    """Fit a principal component regression model."""
    beta_hat = []

    # Compute SVD of X
    U, S, _ = np.linalg.svd(X.T.dot(X), hermitian=True)

    # plt.figure()
    # plt.plot(np.arange(1, len(S)+1), S, marker='x')
    # plt.yscale('log')
    # plt.show()

    # Run PCR
    for k_ in K:
        # Select top k_ principal components
        Z = X.dot(U[:, :k_])
        # Fit linear regression on principal components
        beta_pcr_hat = np.linalg.inv(Z.T.dot(Z)).dot(Z.T).dot(Y)
        beta_hat.append(beta_pcr_hat.flatten())

    return beta_hat, U

def simulate(
    n_simulations=1000, 
    n_sample=10, 
    beta=np.ones((10,)), 
    gamma=np.ones((10, 1)),
    K=[1,],
    F_std=1.,
    eta_std=0.3, 
    noise_std=1.,
    seed=None
):
    """Simulate multiple datasets and PC regression fits."""
    errors = []

    for i in range(n_simulations):
        seed_i = None if seed is None else seed + 99*(i-1)
        _, X, Y = generate_factor_model_data(
            n_sample, beta, gamma, F_std, eta_std, noise_std, seed=seed_i
        )

        # Run regression
        beta_hat, U = fit_pc_regression(X, Y, K=K)

        # Compute prediction error on test data
        seed_test = None if seed is None else seed + 199*(i-1)
        F_test, X_test, _ = generate_factor_model_data(
            n_sample, beta, gamma, F_std, eta_std, noise_std, seed=seed_test
        )
        V_test = F_test.dot(beta.reshape(-1, 1))

        error = np.zeros((len(K),))
        for j, k_ in enumerate(K):
            Z_test = X_test.dot(U[:, :k_])
            Y_pred = Z_test.dot(beta_hat[j].reshape(-1, 1))
            error[j] = np.mean(np.square(V_test - Y_pred))
        errors.append(error)

    return np.array(errors)

if __name__ == "__main__":
    n_simulations = args.n_simulations
    n_sample = args.n_sample
    d = args.d
    k = args.k
    F_std = args.F_std
    eta_std = args.eta_std
    noise_std = args.noise_std
    seed = args.seed

    if seed is None:
        print("Warning: No seed provided. Results may not be reproducible.")

    # Define beta coefficient for factor model (Y_i = beta^T F_i + noise_i)
    beta = np.ones(k) / np.sqrt(k)
    
    # Define gamma for factor model of regressors X
    gamma = np.hstack([np.eye(k), np.ones((k, d - k)) / k]).T

    # Define number of principal components to consider
    K = np.arange(1, d+1)

    # Run simulations
    errors = simulate(
        n_simulations=n_simulations,
        n_sample=n_sample,
        beta=beta,
        gamma=gamma,
        K=K,
        F_std=F_std,
        eta_std=eta_std,
        noise_std=noise_std,
        seed=seed
    )

    """Plot PCR error"""
    plt.plot(K, np.mean(errors, axis=0).T, label='Mean Error', color='C5')
    plt.fill_between(K, 
                     np.quantile(errors, 0.05, axis=0).T, 
                     np.quantile(errors, 0.95, axis=0).T, 
                     color='C5', alpha=0.2, label='90% Interval')
    plt.axvline(x=k, color='black', linestyle='dotted', linewidth=1.)
    plt.title(f"PCR Error  $MSE(\\beta^\\top F_i - (\\hat{{\\beta}}^{{PC}}_{{n,k}})^\\top Z_i)$ ~ n = {n_sample}, d = {d}, k = {k}")
    plt.xlabel("Number of principal components ($k$)")
    plt.ylabel("Error norm")
    plt.legend()
    plt.rc('axes', axisbelow=True)
    plt.grid(axis='x')
    if args.save_plot:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        plots_dir = os.path.join(script_dir, 'plots')
        os.makedirs(plots_dir, exist_ok=True)
        plt.savefig(os.path.join(plots_dir, f'plt_pcr_reg__n={n_sample}_d={d}_k={k}.pdf'))
    plt.show()