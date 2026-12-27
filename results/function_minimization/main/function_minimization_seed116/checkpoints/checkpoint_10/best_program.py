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
    # Seed RNG for reproducibility if a seed is provided
    if seed is not None:
        np.random.seed(seed)
    # Initialize with a random point
    best_x = np.random.uniform(bounds[0], bounds[1])
    best_y = np.random.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    for _ in range(iterations):
        # Simple random search
        x = np.random.uniform(bounds[0], bounds[1])
        y = np.random.uniform(bounds[0], bounds[1])
        value = evaluate_function(x, y)

        if value < best_value:
            best_value = value
            best_x, best_y = x, y

    # ---- NEW HILL‑CLIMBING STEP ----
    # After the random search, refine the best point by exploring its neighbourhood.
    # Use a simple simulated‑annealing style update with a decreasing step size.
    step_size = (bounds[1] - bounds[0]) / 10.0  # initial perturbation magnitude
    for _ in range(200):  # small local search loop
        # Perturb current best point
        nx = best_x + np.random.uniform(-step_size, step_size)
        ny = best_y + np.random.uniform(-step_size, step_size)
        # Keep within bounds
        nx = np.clip(nx, bounds[0], bounds[1])
        ny = np.clip(ny, bounds[0], bounds[1])
        nvalue = evaluate_function(nx, ny)

        # Accept if better (simulated annealing without temperature)
        if nvalue < best_value:
            best_value, best_x, best_y = nvalue, nx, ny

        # Reduce step size gradually
        step_size *= 0.95

    # ---- PATTERN SEARCH REFINE ----
    # After the local hill‑climbing, perform a small pattern search to fine‑tune the result.
    # This step explores moves along each axis with a decreasing step size.
    pattern_step = step_size  # start with the last used step size
    for _ in range(20):
        # Generate candidate moves along +x, -x, +y, -y
        candidates = np.array([
            [best_x + pattern_step, best_y],
            [best_x - pattern_step, best_y],
            [best_x, best_y + pattern_step],
            [best_x, best_y - pattern_step]
        ])
        # Clip to bounds
        candidates = np.clip(candidates, bounds[0], bounds[1])
        values = evaluate_function(candidates[:, 0], candidates[:, 1])

        # Update if any candidate improves the solution
        idx = np.argmin(values)
        if values[idx] < best_value:
            best_value = values[idx]
            best_x, best_y = candidates[idx]
        # Shrink the step size for finer search
        pattern_step *= 0.5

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
