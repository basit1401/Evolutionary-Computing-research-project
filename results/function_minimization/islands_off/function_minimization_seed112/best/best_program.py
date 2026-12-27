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

    # Vectorised random search – generate all candidates in one call
    xs = np.random.uniform(bounds[0], bounds[1], iterations)
    ys = np.random.uniform(bounds[0], bounds[1], iterations)
    values = evaluate_function(xs, ys)
    # Keep the best candidate
    idx = np.argmin(values)
    best_x, best_y, best_value = xs[idx], ys[idx], values[idx]

    # ---- NEW HILL‑CLIMBING STEP ----
    # Refine the best point by exploring its neighbourhood with a decreasing step size.
    step_size = (bounds[1] - bounds[0]) / 5.0
    for _ in range(200):
        nx = best_x + np.random.uniform(-step_size, step_size)
        ny = best_y + np.random.uniform(-step_size, step_size)
        nx = np.clip(nx, bounds[0], bounds[1])
        ny = np.clip(ny, bounds[0], bounds[1])
        nvalue = evaluate_function(nx, ny)
        if nvalue < best_value:
            best_value, best_x, best_y = nvalue, nx, ny
        step_size *= 0.95

    # ---- FINITE‑DIFFERENCE GRADIENT STEP ----
    # Approximate the gradient at the current best point and take a small step
    eps = 1e-5
    grad_x = (evaluate_function(best_x + eps, best_y) - evaluate_function(best_x - eps, best_y)) / (2 * eps)
    grad_y = (evaluate_function(best_x, best_y + eps) - evaluate_function(best_x, best_y - eps)) / (2 * eps)
    step = 0.01
    nx = best_x - step * grad_x
    ny = best_y - step * grad_y
    nx = np.clip(nx, bounds[0], bounds[1])
    ny = np.clip(ny, bounds[0], bounds[1])
    nvalue = evaluate_function(nx, ny)
    if nvalue < best_value:
        best_value, best_x, best_y = nvalue, nx, ny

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
