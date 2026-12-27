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
    # Initialize with a random point
    rng = np.random.default_rng(seed)
    best_x = rng.uniform(bounds[0], bounds[1])
    best_y = rng.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    # Vectorized random search: generate all samples at once
    xs = rng.uniform(bounds[0], bounds[1], size=iterations)
    ys = rng.uniform(bounds[0], bounds[1], size=iterations)
    vals = evaluate_function(xs, ys)  # works element‑wise
    idx = np.argmin(vals)
    best_x, best_y, best_value = xs[idx], ys[idx], vals[idx]

    # ---- Local refinement (hill‑climbing) ----
    # Start with a moderate step size and reduce it gradually.
    step_size = (bounds[1] - bounds[0]) * 0.1
    for _ in range(20):  # 20 refinement iterations
        for dx, dy in [(step_size, 0), (-step_size, 0), (0, step_size), (0, -step_size)]:
            nx, ny = best_x + dx, best_y + dy
            if bounds[0] <= nx <= bounds[1] and bounds[0] <= ny <= bounds[1]:
                val = evaluate_function(nx, ny)
                if val < best_value:
                    best_value, best_x, best_y = val, nx, ny
                    break  # exit direction loop once improvement found
        else:
            step_size *= 0.5  # Reduce step size if no improvement

    return best_x, best_y, best_value


# EVOLVE-BLOCK-END


# This part remains fixed (not evolved)
def evaluate_function(x, y):
    """The complex function we're trying to minimize (vectorized)."""
    # NumPy functions are naturally element‑wise, so this works for scalars
    # and arrays alike.
    return np.sin(x) * np.cos(y) + np.sin(x * y) + (x**2 + y**2) / 20


def run_search():
    x, y, value = search_algorithm()
    return x, y, value


if __name__ == "__main__":
    x, y, value = run_search()
    print(f"Found minimum at ({x}, {y}) with value {value}")
