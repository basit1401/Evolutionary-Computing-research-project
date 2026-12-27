# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5), seed=None):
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
    # Vectorised random search: generate all candidates at once
    rng = np.random.default_rng(seed)
    xs, ys = rng.uniform(bounds[0], bounds[1], size=(iterations, 2)).T
    values = evaluate_function(xs, ys)
    idx = np.argmin(values)
    best_x, best_y, best_value = xs[idx], ys[idx], values[idx]

    # ---- HILL‑CLIMBING STEP ----
    # After the random search, refine the best point by exploring its neighbourhood.
    step_size = (bounds[1] - bounds[0]) / 15.0  # finer initial perturbation
    patience = 50  # stop if no improvement for this many steps
    no_improve = 0
    for _ in range(200):  # reduced local search loop
        # Perturb current best point
        nx = best_x + rng.uniform(-step_size, step_size)
        ny = best_y + rng.uniform(-step_size, step_size)
        # Keep within bounds
        nx = np.clip(nx, bounds[0], bounds[1])
        ny = np.clip(ny, bounds[0], bounds[1])
        nvalue = evaluate_function(nx, ny)

        # Accept if better
        if nvalue < best_value:
            best_value, best_x, best_y = nvalue, nx, ny
            no_improve = 0
        else:
            no_improve += 1
        # Early stopping if no improvement for 'patience' steps
        if no_improve >= patience:
            break
        # Reduce step size gradually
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
