import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--n_sample', type=int, default=1000, help='Number of samples per simulation')
parser.add_argument('--seed', type=int, default=1234, help='Random seed for reproducibility')
parser.add_argument('--save_plot', type=int, default=0, help='Save plot flag (1: save, 0: do not save)')
args = parser.parse_args()

def generate_directions(n_sample=1000, d=10, seed=None):
    """Generate random directions in d-dimensional space."""
    if seed is not None:
        np.random.seed(seed)
    else:        
        np.random.seed()

    # Generate random points on the unit sphere
    X = np.random.normal(0, 1, (n_sample, d))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X

def compute_angles(X, Y):
    """Compute angles between corresponding vectors in X and Y."""
    dot_products = np.sum(X * Y, axis=1)
    norms_X = np.linalg.norm(X, axis=1)
    norms_Y = np.linalg.norm(Y, axis=1)
    inner_prod = dot_products / (norms_X * norms_Y)
    angles = np.arccos(np.abs(inner_prod))
    angles = np.degrees(angles)
    return angles

if __name__ == "__main__":
    n_sample = args.n_sample
    seed = args.seed

    if seed is None:
        print("Warning: No seed provided. Results may not be reproducible.")

    d = [2, 8, 32, 128]

    # Generate directions
    angles = []
    for dim in d:
        x_1 = generate_directions(n_sample=n_sample, d=dim, seed=seed)
        x_2 = generate_directions(n_sample=n_sample, d=dim, seed=seed+199 if seed is not None else None)
        angle = compute_angles(x_1, x_2)
        angles.append(angle)

    # Plot the histograms of angles
    plt.figure()
    for i, angle in enumerate(angles):
        plt.hist(angle, bins=30, alpha=0.5, label='d = {}'.format(d[i]))
    plt.title(f'Histograms of Angles ~ n = {n_sample}')
    plt.xlabel('Angle (degrees)')
    plt.ylabel('Frequency')
    plt.xlim(0, 90)
    plt.xticks([0, 15, 30, 45, 60, 75, 90])
    plt.legend()
    if args.save_plot:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        plots_dir = os.path.join(script_dir, 'plots')
        os.makedirs(plots_dir, exist_ok=True)
        plt.savefig(os.path.join(plots_dir, f'plt_hd_directions__n={n_sample}.pdf'))
    plt.show()