# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5), seed=None, no_improve_stop=200):
    """
    A simple random search algorithm that often gets stuck in local minima.

    Args:
        iterations: Number of iterations to run
        bounds: Bounds for the search space (min, max)

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    # Initialise random generator for reproducibility
    rng = np.random.default_rng(seed)
    best_x = rng.uniform(bounds[0], bounds[1])
    best_y = rng.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    no_improve_counter = 0
    for _ in range(iterations):
        # Vectorised random search (10 candidates at a time)
        xs = rng.uniform(bounds[0], bounds[1], size=10)
        ys = rng.uniform(bounds[0], bounds[1], size=10)
        values = evaluate_function(xs, ys)

        # Find the best candidate in this batch
        idx = np.argmin(values)
        if values[idx] < best_value:
            best_value = values[idx]
            best_x, best_y = xs[idx], ys[idx]
            no_improve_counter = 0
        else:
            no_improve_counter += 1
        if no_improve_counter >= no_improve_stop:
            break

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
