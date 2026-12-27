# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5), seed=None, patience=100):
    """
    A simple random search algorithm with optional early stopping.
    Parameters
    ----------
    iterations : int
        Maximum number of iterations to run.
    bounds : tuple
        Bounds for the search space (min, max).
    seed : int or None
        Optional random seed for reproducibility.
    patience : int
        Number of consecutive non‑improving iterations before stopping early.

    Args:
        iterations: Number of iterations to run
        bounds: Bounds for the search space (min, max)
        seed: Optional seed for reproducibility
        patience: Early‑stopping patience

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    rng = np.random.default_rng(seed)
    # Initialize with a random point
    best_x = rng.uniform(bounds[0], bounds[1])
    best_y = rng.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    no_improve = 0
    for _ in range(iterations):
        # Vectorised random search: generate a small batch of candidates
        batch_size = 50
        xs = rng.uniform(bounds[0], bounds[1], size=batch_size)
        ys = rng.uniform(bounds[0], bounds[1], size=batch_size)
        values = evaluate_function(xs, ys)

        # Find the best candidate in the batch
        min_idx = np.argmin(values)
        min_val = values[min_idx]
        if min_val < best_value:
            best_value = min_val
            best_x, best_y = xs[min_idx], ys[min_idx]
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    # ---- OPTIONAL HILL‑CLIMBING STEP ----
    step_size = (bounds[1] - bounds[0]) / 10.0
    for _ in range(200):
        nx = best_x + rng.uniform(-step_size, step_size)
        ny = best_y + rng.uniform(-step_size, step_size)
        nx = np.clip(nx, bounds[0], bounds[1])
        ny = np.clip(ny, bounds[0], bounds[1])
        nvalue = evaluate_function(nx, ny)
        if nvalue < best_value:
            best_value, best_x, best_y = nvalue, nx, ny
        step_size *= 0.95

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
