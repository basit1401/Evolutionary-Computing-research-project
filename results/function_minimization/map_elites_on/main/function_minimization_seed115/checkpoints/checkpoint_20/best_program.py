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
    # Optional reproducibility
    rng = np.random.default_rng(seed)
    # Initialize with a random point
    best_x = rng.uniform(bounds[0], bounds[1])
    best_y = rng.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    # Vectorised random search with early stopping
    no_improve = 0
    for _ in range(iterations):
        # Generate a batch of candidates
        xs = np.random.uniform(bounds[0], bounds[1], size=50)
        ys = np.random.uniform(bounds[0], bounds[1], size=50)
        values = evaluate_function(xs, ys)  # vectorised evaluate

        # Find the best in this batch
        min_idx = np.argmin(values)
        min_val = values[min_idx]
        if min_val < best_value:
            best_value = min_val
            best_x, best_y = xs[min_idx], ys[min_idx]
            no_improve = 0  # reset counter
        else:
            no_improve += 1
            # stop if no improvement for 20 consecutive batches
            if no_improve >= 20:
                break

    # ---- NEW HILL‑CLIMBING STEP ----
    # After the random search, refine the best point by exploring its neighbourhood.
    # Use a simple simulated‑annealing style update with a decreasing step size.
    step_size = (bounds[1] - bounds[0]) / 10.0  # initial perturbation magnitude
    for _ in range(200):  # small local search loop
        # Perturb current best point
        nx = best_x + rng.uniform(-step_size, step_size)
        ny = best_y + rng.uniform(-step_size, step_size)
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
    """The complex function we're trying to minimize – works with scalars or arrays."""
    x = np.asarray(x)
    y = np.asarray(y)
    return np.sin(x) * np.cos(y) + np.sin(x * y) + (x**2 + y**2) / 20


def run_search(seed=None):
    x, y, value = search_algorithm(seed=seed)
    return x, y, value


if __name__ == "__main__":
    # Example: use a fixed seed for reproducibility
    x, y, value = run_search(seed=42)
    print(f"Found minimum at ({x:.6f}, {y:.6f}) with value {value:.6f}")
