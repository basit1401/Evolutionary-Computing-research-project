# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5)):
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

    # ---- BATCHED RANDOM SEARCH (no early stop) ----
    batch_size = 20  # number of candidates per iteration
    for _ in range(iterations):
        # Generate a batch of random candidates
        xs = np.random.uniform(bounds[0], bounds[1], size=batch_size)
        ys = np.random.uniform(bounds[0], bounds[1], size=batch_size)
        values = evaluate_function(xs, ys)

        # Find the best candidate in the batch
        idx = np.argmin(values)
        if values[idx] < best_value:
            best_value = values[idx]
            best_x, best_y = xs[idx], ys[idx]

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
