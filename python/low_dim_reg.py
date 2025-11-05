import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--n_simulations', type=int, default=10000, help='Number of simulations to run')
parser.add_argument('--n_sample', type=int, default=10, help='Number of samples per simulation')
parser.add_argument('--b', type=float, default=1.0, help='True coefficient value')
parser.add_argument('--x_std', type=float, default=1.0, help='Standard deviation of X')
parser.add_argument('--noise_std', type=float, default=1.0, help='Standard deviation of noise')
parser.add_argument('--seed', type=int, default=1234, help='Random seed for reproducibility')
parser.add_argument('--save_plot', type=int, default=0, help='Save plot flag (1: save, 0: do not save)')
args = parser.parse_args()

def generate_data(n_sample=10, b=1, x_std=1., noise_std=1., seed=None):
    """Generate synthetic linear data with noise."""
    if seed is not None:
        np.random.seed(seed)
    else:        
        np.random.seed()

    X = np.random.normal(0, x_std, (n_sample, 1))
    Y = b * X + np.random.normal(0, noise_std, (n_sample, 1))
    return X, Y

def fit_linear_regression(X, Y):
    """Fit a linear regression model."""
    b_hat = np.linalg.inv(X.T.dot(X)).dot(X.T).dot(Y)
    return b_hat

def simulate(n_simulations=1000, n_sample=10, b=1, x_std=1., noise_std=1., seed=None):
    """Simulate multiple datasets and linear regression fits."""
    b_hats = []
    for i in range(n_simulations):
        seed_i = None if seed is None else seed + 99*(i-1)
        X, Y = generate_data(n_sample, b, x_std, noise_std, seed=seed_i)
        # Run regression
        b_hat = fit_linear_regression(X, Y)
        b_hats.append(b_hat.flatten())
    return np.array(b_hats)

if __name__ == "__main__":
    n_simulations = args.n_simulations
    n_sample = args.n_sample
    b = args.b
    x_std = args.x_std
    noise_std = args.noise_std
    seed = args.seed

    if seed is None:
        print("Warning: No seed provided. Results may not be reproducible.")

    # Run simulation
    b_hats = simulate(
        n_simulations=n_simulations,
        n_sample=n_sample,  
        b=b,
        x_std=x_std,
        noise_std=noise_std,
        seed=seed
    )

    """Plot the distribution of estimated coefficients."""
    plt.hist(b_hats, bins=30, alpha=0.7, color='C0', edgecolor='C0')
    plt.axvline(b, color='black', linestyle='dashed', linewidth=1.5, 
                label='$b$ = {:.1f}'.format(b))
    plt.title(f'Histogram of $\\hat{{b}}_n$ Estimates ~ n = {n_sample}')
    plt.xlabel(f'Estimated Coefficient ({n_simulations} simulations)')
    plt.ylabel(f'Frequency')
    plt.legend()
    if args.save_plot:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        plots_dir = os.path.join(script_dir, 'plots')
        os.makedirs(plots_dir, exist_ok=True)
        plt.savefig(os.path.join(plots_dir, f'plt_low_dim_reg__n={n_sample}.pdf'))
    plt.show()