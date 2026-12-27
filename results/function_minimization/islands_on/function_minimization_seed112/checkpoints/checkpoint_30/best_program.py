# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5), seed=None, max_local_iters=100):
    """
    A simple random search algorithm that often gets stuck in local minima.

    Args:
        iterations: Number of iterations to run
        bounds: Bounds for the search space (min, max)

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    # Initialize with a random point
    if seed is not None:
        np.random.seed(seed)  # reproducibility
    best_x = np.random.uniform(bounds[0], bounds[1])
    best_y = np.random.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    # Vectorised random search – evaluate many points at once
    cand_x = np.random.uniform(bounds[0], bounds[1], size=iterations)
    cand_y = np.random.uniform(bounds[0], bounds[1], size=iterations)
    cand_vals = evaluate_function(cand_x, cand_y)

    # Pick the best candidate
    idx = np.argmin(cand_vals)
    best_x, best_y, best_value = cand_x[idx], cand_y[idx], cand_vals[idx]

    # ---- NEW HILL‑CLIMBING STEP (vectorised) ----
    # A small batch of candidates is evaluated each iteration to
    # explore the neighbourhood more thoroughly.
    step_size = (bounds[1] - bounds[0]) / 10.0
    local_iters = 100  # can be overridden via keyword argument
    for _ in range(local_iters):
        # Generate a batch of 20 perturbations
        batch = np.random.uniform(-step_size, step_size, size=(20, 2))
        cand_x = best_x + batch[:, 0]
        cand_y = best_y + batch[:, 1]
        # Keep within bounds
        cand_x = np.clip(cand_x, bounds[0], bounds[1])
        cand_y = np.clip(cand_y, bounds[0], bounds[1])
        cand_vals = evaluate_function(cand_x, cand_y)
        # Keep the best candidate from the batch
        idx = np.argmin(cand_vals)
        if cand_vals[idx] < best_value:
            best_value, best_x, best_y = cand_vals[idx], cand_x[idx], cand_y[idx]
        step_size *= 0.9  # faster decay

    return best_x, best_y, best_value


# EVOLVE-BLOCK-END


# This part remains fixed (not evolved)
def evaluate_function(x, y):
    """The complex function we're trying to minimize – works with scalars or arrays."""
    return np.sin(x) * np.cos(y) + np.sin(x * y) + (x**2 + y**2) / 20


def run_search():
    x, y, value = search_algorithm()
    return x, y, value


if __name__ == "__main__":
    x, y, value = run_search()
    print(f"Found minimum at ({x}, {y}) with value {value}")
