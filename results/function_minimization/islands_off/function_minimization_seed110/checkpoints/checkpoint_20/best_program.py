# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5), seed=None):
    """
    A simple random search algorithm that often gets stuck in local minima.

    Args:
        iterations: Number of iterations to run
        bounds: Bounds for the search space (min, max)

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    # Initialise a random number generator (allows reproducibility)
    rng = np.random.default_rng(seed)
    best_x = rng.uniform(bounds[0], bounds[1])
    best_y = rng.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    # Early‑stopping parameters
    patience = 100
    no_improve_counter = 0

    for _ in range(iterations):
        # Batch random search (vectorised)
        xs = rng.uniform(bounds[0], bounds[1], size=10)
        ys = rng.uniform(bounds[0], bounds[1], size=10)
        values = evaluate_function(xs, ys)

        # Find the best candidate in the batch
        min_idx = np.argmin(values)
        if values[min_idx] < best_value:
            best_value = values[min_idx]
            best_x, best_y = xs[min_idx], ys[min_idx]
            no_improve_counter = 0
        else:
            no_improve_counter += 1
            if no_improve_counter >= patience:
                break

    # ---- HILL‑CLIMBING STEP ----
    step_size = (bounds[1] - bounds[0]) / 20.0
    for _ in range(200):
        nx = best_x + rng.uniform(-step_size, step_size)
        ny = best_y + rng.uniform(-step_size, step_size)
        nvalue = evaluate_function(nx, ny)

        if nvalue < best_value:
            best_value, best_x, best_y = nvalue, nx, ny

        # Gradually reduce the step size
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
