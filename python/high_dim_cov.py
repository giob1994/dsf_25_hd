import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--n_simulations', type=int, default=10000, help='Number of simulations to run')
parser.add_argument('--n_sample', type=int, default=500, help='Number of samples per simulation')
parser.add_argument('--d', type=int, default=150, help='Number of regressors')
parser.add_argument('--seed', type=int, default=1234, help='Random seed for reproducibility')
parser.add_argument('--save_plot', type=int, default=0, help='Save plot flag (1: save, 0: do not save)')
args = parser.parse_args()

def generate_data(n_sample=10, d=2, seed=None):
    """Generate synthetic linear data with noise."""
    if seed is not None:
        np.random.seed(seed)
    else:        
        np.random.seed()

    X = np.random.normal(0, 1, (n_sample, d))
    return X

def simulate(n_simulations=1000, n_sample=10, d=2, seed=None):
    """Simulate multiple datasets and linear regression fits."""
    covariances = []
    for i in range(n_simulations):
        seed_i = None if seed is None else seed + 99*(i-1)
        X = generate_data(n_sample, d=d, seed=seed_i)
        # Estimate covariance matrix
        cov_X = np.cov(X, rowvar=False)
        covariances.append(cov_X)
    return covariances

if __name__ == "__main__":
    n_simulations = args.n_simulations
    n_sample = args.n_sample
    d = args.d
    seed = args.seed

    if seed is None:
        print("Warning: No seed provided. Results may not be reproducible.")

    # Run simulation
    covariances = simulate(
        n_simulations=n_simulations,
        n_sample=n_sample,
        d=d,
        seed=seed
    )

    # Aspect ratio
    alpha = d / n_sample

    # Compute error from identity matrix
    identity = np.eye(d)
    errors = np.array([np.linalg.norm(cov - identity, ord=2) for cov in covariances])

    # Plot histogram of errors
    plt.hist(errors, bins=30, alpha=0.7, color='C0', edgecolor='C0')
    plt.title(f'Histogram of $||\\hat{{\\Gamma}}_n - \\Gamma||$ ~ $\\alpha$ = {alpha:.2f}')
    plt.axvline(0, color='black', linestyle='dashed', linewidth=1.5)
    plt.axvline(1.0, color='black', linestyle='dotted', linewidth=1.)
    plt.xlabel(f'Error Norm ({n_simulations} simulations)')
    plt.ylabel('Frequency')
    if args.save_plot:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        plots_dir = os.path.join(script_dir, 'plots')
        os.makedirs(plots_dir, exist_ok=True)
        plt.savefig(os.path.join(plots_dir, f'plt_high_dim_cov__alpha={alpha:.2f}.pdf'))
    plt.show()