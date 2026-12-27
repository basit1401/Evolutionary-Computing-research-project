# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=800, bounds=(-5, 5)):
    """
    A simple random search algorithm that often gets stuck in local minima.

    Args:
        iterations: Number of iterations to run
        bounds: Bounds for the search space (min, max)

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    # Use a local RNG for reproducibility and better randomness
    rng = np.random.default_rng()
    # Initialize with a random point
    best_x = rng.uniform(bounds[0], bounds[1])
    best_y = rng.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    # Vectorised batch search – evaluate 5 candidates per iteration
    for _ in range(iterations):
        xs = rng.uniform(bounds[0], bounds[1], size=5)
        ys = rng.uniform(bounds[0], bounds[1], size=5)
        vals = np.sin(xs) * np.cos(ys) + np.sin(xs * ys) + (xs**2 + ys**2) / 20
        min_idx = np.argmin(vals)
        if vals[min_idx] < best_value:
            best_value, best_x, best_y = vals[min_idx], xs[min_idx], ys[min_idx]

    # ---- Local refinement (hill‑climbing) ----
    step_size = (bounds[1] - bounds[0]) * 0.1
    for _ in range(20):
        improved = False
        for dx, dy in [(step_size, 0), (-step_size, 0), (0, step_size), (0, -step_size)]:
            nx, ny = best_x + dx, best_y + dy
            if bounds[0] <= nx <= bounds[1] and bounds[0] <= ny <= bounds[1]:
                val = evaluate_function(nx, ny)
                if val < best_value:
                    best_value, best_x, best_y = val, nx, ny
                    improved = True
        if not improved:
            step_size *= 0.5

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
