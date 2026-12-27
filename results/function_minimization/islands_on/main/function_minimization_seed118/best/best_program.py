# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np
# Global seed removed to allow diverse random runs


def search_algorithm(iterations=1000, bounds=(-5, 5)):
    """
    A simple random search algorithm that often gets stuck in local minima.

    Args:
        iterations: Number of iterations to run
        bounds: Bounds for the search space (min, max)

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    # Initialize with a random point and evaluate once
    best_x = np.random.uniform(bounds[0], bounds[1])
    best_y = np.random.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    # Vectorised random search – generate many candidates at once
    # and keep only the best among them.
    # This keeps the logic identical but removes the Python loop overhead.
    batch_size = 100
    for _ in range(iterations // batch_size):
        xs, ys = np.random.uniform(bounds[0], bounds[1], (2, batch_size))
        values = evaluate_function(xs, ys)
        min_idx = np.argmin(values)
        if values[min_idx] < best_value:
            best_value = values[min_idx]
            best_x, best_y = xs[min_idx], ys[min_idx]

    # Hill‑climbing with adaptive step size
    step = (bounds[1] - bounds[0]) * 0.1
    for _ in range(100):
        # try a few small perturbations
        for dx, dy in [(step,0), (-step,0), (0,step), (0,-step)]:
            nx, ny = best_x + dx, best_y + dy
            if bounds[0] <= nx <= bounds[1] and bounds[0] <= ny <= bounds[1]:
                nval = evaluate_function(nx, ny)
                if nval < best_value:
                    best_value, best_x, best_y = nval, nx, ny
        # decay the step size to focus search locally
        step *= 0.95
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
