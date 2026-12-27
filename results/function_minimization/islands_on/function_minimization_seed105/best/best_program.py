# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5)):
    """
    A simple random search algorithm that often gets stuck in local minima.

    Args:
        iterations: Number of iterations to run
        bounds: Bounds for the search space (min, max)

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    # Initialize with a random point
    best_x = np.random.uniform(bounds[0], bounds[1])
    best_y = np.random.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    # Vectorised random search – generate many candidates at once
    rng = np.random.default_rng()
    samples = rng.uniform(bounds[0], bounds[1], size=(iterations, 2))
    # Vectorised evaluation of all samples
    values = np.vectorize(evaluate_function)(samples[:, 0], samples[:, 1])
    min_idx = np.argmin(values)
    best_x, best_y = samples[min_idx]
    best_value = values[min_idx]

    # --- Local hill‑climbing phase -------------------------------------------------
    # After the global random search, perform a few small perturbations around
    # the best point to refine the solution.  This keeps the algorithm
    # lightweight while often reducing the objective value.
    # --- Local hill‑climbing phase -------------------------------------------------
    # Reduce perturbations to 50 and add early‑stop if no improvement
    # Vectorised one‑step hill‑climbing: generate 50 perturbed candidates at once
    # Reuse the existing RNG and vectorise the hill‑climbing step
    # Increase the number of local perturbations for a finer search
    perturbations = rng.normal(scale=0.1, size=(200, 2))
    cand_x = np.clip(best_x + perturbations[:, 0], bounds[0], bounds[1])
    cand_y = np.clip(best_y + perturbations[:, 1], bounds[0], bounds[1])
    cand_values = np.vectorize(evaluate_function)(cand_x, cand_y)
    min_idx = np.argmin(cand_values)
    # Update only if an improvement is found
    if cand_values[min_idx] < best_value:
        best_value = cand_values[min_idx]
        best_x, best_y = cand_x[min_idx], cand_y[min_idx]

    return best_x, best_y, best_value


# EVOLVE-BLOCK-END


# This part remains fixed (not evolved)
def evaluate_function(x, y):
    """The complex function we're trying to minimize"""
    return np.sin(x) * np.cos(y) + np.sin(x * y) + (x**2 + y**2) / 20


def run_search():
    x, y, value = search_algorithm()
    return x, y, value


if __name__ == "__main__":
    x, y, value = run_search()
    print(f"Found minimum at ({x}, {y}) with value {value}")
