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
    # Initialise with a random point using a generator for reproducibility
    rng = np.random.default_rng()
    best_x = rng.uniform(bounds[0], bounds[1])
    best_y = rng.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    # Parameters for batch search and early stopping
    batch_size = 200          # candidates per iteration
    no_improve = 0
    max_no_improve = 100      # stop if no better point for many iterations

    for _ in range(iterations):
        # Generate a batch of random points
        xs = rng.uniform(bounds[0], bounds[1], size=batch_size)
        ys = rng.uniform(bounds[0], bounds[1], size=batch_size)

        # Vectorised evaluation
        values = evaluate_function(xs, ys)

        # Best candidate in this batch
        idx = np.argmin(values)
        x, y, value = xs[idx], ys[idx], values[idx]

        # Hill‑climbing refinement
        step = 0.1
        for _ in range(5):
            # Generate 5 perturbations in one go
            deltas = rng.uniform(-step, step, size=(5, 2))
            candidates = np.column_stack((x, y)) + deltas
            vals = evaluate_function(candidates[:, 0], candidates[:, 1])
            best_idx = np.argmin(vals)
            if vals[best_idx] < value:
                x, y = candidates[best_idx]
                value = vals[best_idx]
                step *= 0.9

        # Update best solution
        if value < best_value:
            best_value, best_x, best_y = value, x, y
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= max_no_improve:
                break   # early stop if no progress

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
