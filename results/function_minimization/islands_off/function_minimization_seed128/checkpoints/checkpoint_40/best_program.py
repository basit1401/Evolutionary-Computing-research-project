# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5), seed: int | None = None, patience: int = 50):
    """
    A simple random search algorithm that often gets stuck in local minima.

    Args:
        iterations: Number of iterations to run
        bounds: Bounds for the search space (min, max)

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    # Initialise a reproducible random number generator
    rng = np.random.default_rng(seed)
    best_x = rng.uniform(bounds[0], bounds[1])
    best_y = rng.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    # Vectorised batch search with early stopping
    no_improve = 0
    batch_size = 200  # larger batch for better coverage
    for _ in range(iterations):
        xs = rng.uniform(bounds[0], bounds[1], batch_size)
        ys = rng.uniform(bounds[0], bounds[1], batch_size)
        # Direct broadcast evaluation – much faster than np.vectorize
        values = evaluate_function(xs, ys)

        min_idx = np.argmin(values)
        if values[min_idx] < best_value:
            best_value = values[min_idx]
            best_x, best_y = xs[min_idx], ys[min_idx]
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    # Local refinement: small perturbations around the best point
    for _ in range(30):
        x = best_x + rng.uniform(-0.1, 0.1)
        y = best_y + rng.uniform(-0.1, 0.1)
        value = evaluate_function(x, y)
        if value < best_value:
            best_value, best_x, best_y = value, x, y

    # Guard against NaN results
    if np.isnan(best_value):
        best_value = np.inf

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
