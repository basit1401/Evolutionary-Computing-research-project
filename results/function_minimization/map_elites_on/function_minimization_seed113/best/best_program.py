# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5), seed=None, batch=10, hill_iters=100):
    """
    A hybrid random + hill‑climbing search.

    Args:
        iterations: Number of outer iterations to run
        bounds: Bounds for the search space (min, max)
        seed: Optional random seed for reproducibility
        batch: Number of random candidates evaluated per iteration

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    rng = np.random.default_rng(seed)

    # Initialize with a random point
    best_x = rng.uniform(bounds[0], bounds[1])
    best_y = rng.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    for _ in range(iterations):
        # Generate a batch of random candidates
        xs = rng.uniform(bounds[0], bounds[1], size=batch)
        ys = rng.uniform(bounds[0], bounds[1], size=batch)
        values = evaluate_function(xs, ys)

        # Find the best candidate in the batch
        idx = np.argmin(values)
        if values[idx] < best_value:
            best_value = values[idx]
            best_x, best_y = xs[idx], ys[idx]

    # Simple hill‑climbing refinement with early‑exit
    step = (bounds[1] - bounds[0]) * 0.01
    no_improve = 0
    max_hill_iter = 100  # can be overridden via keyword argument
    for _ in range(max_hill_iter):
        # Explore a small neighbourhood, clipped to bounds
        xs = np.clip(best_x + rng.uniform(-step, step, size=20), bounds[0], bounds[1])
        ys = np.clip(best_y + rng.uniform(-step, step, size=20), bounds[0], bounds[1])
        values = evaluate_function(xs, ys)
        idx = np.argmin(values)
        if values[idx] < best_value:
            best_value = values[idx]
            best_x, best_y = xs[idx], ys[idx]
            no_improve = 0
        else:
            step *= 0.5
            no_improve += 1
            # Early exit if step is tiny or no improvement for several iterations
            if step < 1e-8 or no_improve >= 5:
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
