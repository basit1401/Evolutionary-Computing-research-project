# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5), patience=100):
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

    # ----- Random + Hill‑Climbing with Restarts -----
    for _ in range(iterations):
        # Random restart
        x = np.random.uniform(bounds[0], bounds[1])
        y = np.random.uniform(bounds[0], bounds[1])
        value = evaluate_function(x, y)

        # Hill‑climb from the random point
        local_x, local_y, local_val = x, y, value
        for _ in range(patience):
            # Small Gaussian perturbation around current best
            dx = np.random.normal(scale=0.1)
            dy = np.random.normal(scale=0.1)
            nx, ny = local_x + dx, local_y + dy
            # Keep inside bounds
            nx = np.clip(nx, bounds[0], bounds[1])
            ny = np.clip(ny, bounds[0], bounds[1])
            nval = evaluate_function(nx, ny)

            if nval < local_val:
                local_x, local_y, local_val = nx, ny, nval

        # Accept the best found in this restart if better than global best
        if local_val < best_value:
            best_value = local_val
            best_x, best_y = local_x, local_y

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
