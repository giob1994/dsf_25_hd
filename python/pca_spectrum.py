import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--n_simulations', type=int, default=1000, help='Number of simulations to run')
parser.add_argument('--n_sample', type=int, default=2000, help='Number of samples per simulation')
parser.add_argument('--d', type=int, default=50, help='Number of regressors')
parser.add_argument('--k', type=int, default=10, help='Number of factors')
parser.add_argument('--F_std', type=float, default=1.0, help='Standard deviation of factors')
parser.add_argument('--eta_std', type=float, default=0.1, help='Standard deviation of eta')
parser.add_argument('--seed', type=int, default=1234, help='Random seed for reproducibility')
parser.add_argument('--save_plot', type=int, default=0, help='Save plot flag (1: save, 0: do not save)')
args = parser.parse_args()

def generate_factor_model_data(
    n_sample=10, 
    gamma=np.ones((10, 1)),
    F_std=1.,
    eta_std=0.3, 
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

    # Generate data
    X = F.dot(gamma.T) + eta
    return X

def simulate(
    n_simulations=1000, 
    n_sample=10, 
    gamma=np.ones((10, 1)),
    F_std=1.,
    eta_std=0.3, 
    seed=None
):
    """Run simulations to compute the spectrum of X."""
    singular_vals = []

    for i in range(n_simulations):
        seed_i = None if seed is None else seed + 99*(i-1)
        X = generate_factor_model_data(
            n_sample, gamma, F_std, eta_std, seed=seed_i
        )
    
        # Compute SVD of X
        _, S, _ = np.linalg.svd(X.T.dot(X), hermitian=True)
        singular_vals.append(S)
    
    return np.array(singular_vals)

if __name__ == "__main__":
    n_simulations = args.n_simulations
    n_sample = args.n_sample
    d = args.d
    k = args.k
    F_std = args.F_std
    eta_std = args.eta_std
    seed = args.seed

    if seed is None:
        print("Warning: No seed provided. Results may not be reproducible.")
    
    # Define gamma for factor model of regressors X
    gamma = np.hstack([np.eye(k), np.ones((k, d - k)) / k]).T

    # Run simulations
    singular_vals = simulate(
        n_simulations=n_simulations,
        n_sample=n_sample,
        gamma=gamma,
        F_std=F_std,
        eta_std=eta_std,
        seed=seed
    )

    """Plot spectrum of X^T X"""
    plt.figure()
    plt.semilogy(np.arange(1, d+1), np.mean(singular_vals, axis=0), color="C4", marker='.')
    plt.fill_between(np.arange(1, d+1), 
                     np.quantile(singular_vals, 0.05, axis=0).T, 
                     np.quantile(singular_vals, 0.95, axis=0).T, 
                     color='C4', alpha=0.2, label='90% Interval')
    plt.axvline(x=k, color='black', linestyle='dotted', linewidth=1.)
    plt.title(f'Spectrum of $\\hat{{\\Gamma}}_n$, Factor Model ~ n = {n_sample}, d = {d}, k = {k}')
    plt.ylabel('Singular Value ($s_j$)')
    plt.xlabel('Index ($j$)')
    plt.rc('axes', axisbelow=True)
    plt.grid(axis='x')
    if args.save_plot:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        plots_dir = os.path.join(script_dir, 'plots')
        os.makedirs(plots_dir, exist_ok=True)
        plt.savefig(os.path.join(plots_dir, f'plt_pca_spectrum__n={n_sample}_d={d}_k={k}.pdf'))
    plt.show()