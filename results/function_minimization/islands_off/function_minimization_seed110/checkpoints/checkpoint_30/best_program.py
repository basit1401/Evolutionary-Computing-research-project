# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5), seed=None, patience=100, batch_size=10):
    """
    A simple random search algorithm with optional early stopping.
    Parameters
    ----------
    iterations : int
        Maximum number of iterations.
    bounds : tuple
        Search space bounds (min, max).
    seed : int | None
        Random seed for reproducibility.
    patience : int
        Number of consecutive non‑improving iterations before stopping early.
    batch_size : int
        Number of candidates evaluated per iteration (default 1).

    Args:
        iterations: Number of iterations to run
        bounds: Bounds for the search space (min, max)
        seed: Optional seed for the random number generator.
        patience: Early‑stopping patience.
        batch_size: Number of candidates per iteration.

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    rng = np.random.default_rng(seed)
    # Initialize with a random point
    best_x = rng.uniform(bounds[0], bounds[1])
    best_y = rng.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    no_improve_counter = 0
    for _ in range(iterations):
        # Batch random search – works for batch_size==1 as well
        xs = rng.uniform(bounds[0], bounds[1], size=batch_size)
        ys = rng.uniform(bounds[0], bounds[1], size=batch_size)
        values = evaluate_function(xs, ys)

        # Find the best candidate in the batch
        min_idx = np.argmin(values)
        if values[min_idx] < best_value:
            best_value = values[min_idx]
            best_x, best_y = xs[min_idx], ys[min_idx]
            no_improve_counter = 0
        else:
            no_improve_counter += 1
            if no_improve_counter >= patience:
                break

    # ---- HILL‑CLIMBING STEP ----
    # After the random search, refine the best point by exploring its neighbourhood.
    # Use a simple decreasing step size strategy.
    step_size = (bounds[1] - bounds[0]) / 20.0
    for _ in range(200):
        nx = best_x + rng.uniform(-step_size, step_size)
        ny = best_y + rng.uniform(-step_size, step_size)
        nx, ny = np.clip([nx, ny], bounds[0], bounds[1])
        nvalue = evaluate_function(nx, ny)

        if nvalue < best_value:
            best_value, best_x, best_y = nvalue, nx, ny

        step_size *= 0.95

    # ---- SIMULATED ANNEALING STEP (optional) ----
    # If the hill‑climbing did not improve the solution, try a short annealing run.
    # This adds diversity and can escape shallow local minima.
    temp = (bounds[1] - bounds[0]) / 2.0   # initial temperature
    for _ in range(100):
        # propose a new point in the neighbourhood
        nx = best_x + rng.uniform(-step_size, step_size)
        ny = best_y + rng.uniform(-step_size, step_size)
        nx, ny = np.clip([nx, ny], bounds[0], bounds[1])
        nvalue = evaluate_function(nx, ny)

        # Metropolis criterion
        if nvalue < best_value or rng.uniform() < np.exp((best_value - nvalue) / temp):
            best_value, best_x, best_y = nvalue, nx, ny

        # cool down
        temp *= 0.95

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
