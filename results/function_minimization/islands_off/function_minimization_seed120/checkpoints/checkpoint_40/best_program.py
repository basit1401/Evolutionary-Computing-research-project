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

    # Random search – keep exploring for the full budget
    for _ in range(iterations):
        x = rng.uniform(bounds[0], bounds[1])
        y = rng.uniform(bounds[0], bounds[1])
        value = evaluate_function(x, y)
        if value < best_value:
            best_value = value
            best_x, best_y = x, y

    # Quick local refinement (hill‑climbing)
    step = (bounds[1] - bounds[0]) * 0.02
    for _ in range(100):
        cand_x = best_x + rng.uniform(-step, step)
        cand_y = best_y + rng.uniform(-step, step)
        cand_val = evaluate_function(cand_x, cand_y)
        if cand_val < best_value:
            best_value, best_x, best_y = cand_val, cand_x, cand_y
        step *= 0.95

    # Random‑restart phase to increase diversity
    restarts = 3
    for _ in range(restarts):
        rand_x, rand_y = rng.uniform(bounds[0], bounds[1], size=2)
        rand_val = evaluate_function(rand_x, rand_y)
        if rand_val < best_value:
            best_value, best_x, best_y = rand_val, rand_x, rand_y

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
