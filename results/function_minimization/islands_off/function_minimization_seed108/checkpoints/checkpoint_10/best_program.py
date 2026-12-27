# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5), early_stop=50, seed=None):
    """
    A simple random search algorithm that often gets stuck in local minima.

    Args:
        iterations: Number of iterations to run
        bounds: Bounds for the search space (min, max)
        early_stop: Stop if no improvement for this many consecutive iterations
        seed: Optional seed for reproducibility

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    if seed is not None:
        np.random.seed(seed)  # Ensure reproducibility

    # Initialize with a random point
    best_x = np.random.uniform(bounds[0], bounds[1])
    best_y = np.random.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    # Full random search – no early stopping
    for _ in range(iterations):
        x = np.random.uniform(bounds[0], bounds[1])
        y = np.random.uniform(bounds[0], bounds[1])
        value = evaluate_function(x, y)
        if value < best_value:
            best_value = value
            best_x, best_y = x, y

    # ---- HILL‑CLIMBING REFINE ----
    # After the random search, perform a small local search around the best point.
    step_size = (bounds[1] - bounds[0]) / 10.0
    for _ in range(200):
        nx = best_x + np.random.uniform(-step_size, step_size)
        ny = best_y + np.random.uniform(-step_size, step_size)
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
