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
    if seed is not None:
        np.random.seed(seed)
    # Initialize with a random point
    best_x = np.random.uniform(bounds[0], bounds[1])
    best_y = np.random.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    # Vectorised random search for the first half of the iterations (batch of 10 per iteration)
    half = iterations // 2
    for _ in range(half):
        xs = np.random.uniform(bounds[0], bounds[1], size=10)
        ys = np.random.uniform(bounds[0], bounds[1], size=10)
        values = evaluate_function(xs, ys)
        min_idx = np.argmin(values)
        if values[min_idx] < best_value:
            best_value = values[min_idx]
            best_x, best_y = xs[min_idx], ys[min_idx]

    # Vectorised hill‑climbing: evaluate a small batch of perturbations per iteration
    no_improve = 0
    # Initial perturbation scale
    scale = 0.1
    for _ in range(iterations - half):
        # Generate a batch of 20 candidates around the current best
        xs = best_x + np.random.normal(scale=scale, size=20)
        ys = best_y + np.random.normal(scale=scale, size=20)
        # Keep candidates within bounds
        xs = np.clip(xs, bounds[0], bounds[1])
        ys = np.clip(ys, bounds[0], bounds[1])
        values = evaluate_function(xs, ys)
        min_idx = np.argmin(values)
        if values[min_idx] < best_value:
            best_value = values[min_idx]
            best_x, best_y = xs[min_idx], ys[min_idx]
            no_improve = 0
            # If we improved, reset scale to explore more widely
            scale = 0.1
        else:
            no_improve += 1
            # Reduce the perturbation scale more aggressively after several non‑improving steps
            if no_improve % 5 == 0:
                scale = max(scale * 0.5, 1e-3)
        # early stopping if no improvement for 100 consecutive iterations
        if no_improve >= 100:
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
