# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=800, bounds=(-5, 5), seed=None):
    """
    A simple random search algorithm that often gets stuck in local minima.

    Args:
        iterations: Number of iterations to run
        bounds: Bounds for the search space (min, max)

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    rng = np.random.default_rng(seed)
    # Initialize with a random point
    best_x = rng.uniform(*bounds)
    best_y = rng.uniform(*bounds)
    best_value = evaluate_function(best_x, best_y)

    # Vectorised evaluation of a batch of points
    batch_size = 50  # smaller batches for finer‑grained search
    no_improve = 0
    for _ in range(iterations // batch_size):
        xs = rng.uniform(*bounds, size=batch_size)
        ys = rng.uniform(*bounds, size=batch_size)
        # evaluate_function now accepts array inputs
        values = evaluate_function(xs, ys)

        # keep the best point found so far
        min_idx = np.argmin(values)
        if values[min_idx] < best_value:
            best_value = values[min_idx]
            best_x, best_y = xs[min_idx], ys[min_idx]
            no_improve = 0

    # ---------- Hill‑climbing refinement ----------
    # Try a few small perturbations around the best point found.
    # This step is cheap but often improves the final value.
    # Add a very light simulated‑annealing loop to escape shallow local minima
    for _ in range(20):
        # random step size from a normal distribution
        step = rng.normal(scale=0.1, size=2)
        # temperature schedule: decrease step variance gradually
        temp = 0.1 * (1 - _ / 20)  # linear cooling
        step = rng.normal(scale=temp, size=2)
        cand_x, cand_y = best_x + step[0], best_y + step[1]
        # clip to bounds
        cand_x = np.clip(cand_x, *bounds)
        cand_y = np.clip(cand_y, *bounds)
        cand_value = evaluate_function(cand_x, cand_y)
        if cand_value < best_value:
            best_value, best_x, best_y = cand_value, cand_x, cand_y

    return best_x, best_y, best_value


# EVOLVE-BLOCK-END


# This part remains fixed (not evolved)
def evaluate_function(x, y):
    """The complex function we're trying to minimize – works with scalars or arrays."""
    # Vectorise the scalar implementation so it can handle NumPy arrays
    return np.sin(x) * np.cos(y) + np.sin(x * y) + (x**2 + y**2) / 20


def run_search():
    x, y, value = search_algorithm()
    return x, y, value


if __name__ == "__main__":
    x, y, value = run_search()
    print(f"Found minimum at ({x}, {y}) with value {value}")
