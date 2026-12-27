# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=800, bounds=(-5, 5), seed=None, patience=100):
    """
    A simple random search algorithm that often gets stuck in local minima.

    Args:
        iterations: Number of iterations to run
        bounds: Bounds for the search space (min, max)

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    # Initialize with a random point
    # If no seed is provided, create a deterministic RNG for reproducibility
    # Use a deterministic RNG; fall back to a fixed seed if none provided
    rng = np.random.default_rng(seed if seed is not None else 42)
    best_x = rng.uniform(bounds[0], bounds[1])
    best_y = rng.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    no_improve = 0
    # Use the patience value passed as a parameter (no shadowing)
    for _ in range(iterations):
        # Vectorised random search: generate a larger batch of candidates
        batch_size = 200  # larger batch, more candidates per iteration
        xs = rng.uniform(bounds[0], bounds[1], size=batch_size)
        ys = rng.uniform(bounds[0], bounds[1], size=batch_size)
        values = evaluate_function(xs, ys)

        min_val = np.min(values)
        if min_val < best_value:
            best_idx = np.argmin(values)  # only compute argmin if we actually need it
            best_value = min_val
            best_x, best_y = xs[best_idx], ys[best_idx]
            no_improve = 0
        else:
            no_improve += 1
            # Stop early if we haven't improved for a few consecutive batches
            if no_improve >= patience // 5:
                break

    # ---- ENHANCED LOCAL SEARCH ----
    # After the random search, refine the best point using a simple simulated‑annealing style loop.
    # Start with a relatively large step size and decay it aggressively
    step_size = (bounds[1] - bounds[0]) / 10.0
    for _ in range(200):
        nx = best_x + rng.uniform(-step_size, step_size)
        ny = best_y + rng.uniform(-step_size, step_size)
        nx = np.clip(nx, bounds[0], bounds[1])
        ny = np.clip(ny, bounds[0], bounds[1])
        nvalue = evaluate_function(nx, ny)
        if nvalue < best_value:
            best_value, best_x, best_y = nvalue, nx, ny
        # Gradual decay to allow finer exploration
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
