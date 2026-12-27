# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5), seed=None):
    """
    A simple simulated‑annealing search algorithm.
    The algorithm starts from a random point and explores the space by
    accepting worse solutions with a probability that decreases over time.
    This helps escape local minima and often finds a better global minimum
    than plain random search.

    Args:
        iterations: Number of iterations to run
        bounds: Bounds for the search space (min, max)
        seed: Optional seed for reproducibility

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    rng = np.random.default_rng(seed)

    # Initial solution
    best_x = rng.uniform(bounds[0], bounds[1])
    best_y = rng.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    # Temperature schedule (geometric cooling)
    T0 = 1.0
    alpha = 0.99
    T = T0

    for _ in range(iterations):
        # Propose a new point by perturbing the current best
        x = rng.uniform(bounds[0], bounds[1])
        y = rng.uniform(bounds[0], bounds[1])
        value = evaluate_function(x, y)

        # Acceptance criterion
        if value < best_value or rng.random() < np.exp((best_value - value) / T):
            best_value = value
            best_x, best_y = x, y

        # Cool down
        T *= alpha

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
