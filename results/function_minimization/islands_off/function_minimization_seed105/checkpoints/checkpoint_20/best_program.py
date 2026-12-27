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
    rng = np.random.default_rng()          # use a generator for reproducibility and speed
    best_x = rng.uniform(bounds[0], bounds[1])
    best_y = rng.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    no_improve = 0
    max_no_improve = 100  # stop if no better point for many iterations
    # Vectorised batch search: evaluate many candidates per iteration
    batch_size = 200  # number of candidates per batch
    for _ in range(iterations):
        # Generate a batch of random points
        xs = rng.uniform(bounds[0], bounds[1], size=batch_size)
        ys = rng.uniform(bounds[0], bounds[1], size=batch_size)
        # Evaluate all candidates in a single call
        values = evaluate_function(xs, ys) if hasattr(evaluate_function, "__call__") else np.vectorize(evaluate_function)(xs, ys)

        # Find the best candidate in this batch
        idx = np.argmin(values)
        x, y, value = xs[idx], ys[idx], values[idx]

        # --- Hill‑climbing refinement on the selected candidate ---
        step = 0.1
        for _ in range(5):
            x_local = x + rng.uniform(-step, step)
            y_local = y + rng.uniform(-step, step)
            local_val = evaluate_function(x_local, y_local)
            if local_val < value:
                x, y, value = x_local, y_local, local_val
                step *= 0.9

        if value < best_value:
            best_value = value
            best_x, best_y = x, y
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= max_no_improve:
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
