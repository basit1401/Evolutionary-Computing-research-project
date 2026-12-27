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

    # Early‑stop counter: stop if no improvement for 200 consecutive iterations
    no_improve = 0
    # Batch size for vectorised sampling
    batch = 100
    for _ in range(iterations // batch):
        # Generate a batch of candidates in one go
        xs = np.random.uniform(bounds[0], bounds[1], size=batch)
        ys = np.random.uniform(bounds[0], bounds[1], size=batch)
        # Faster evaluation than np.vectorize
        vals = np.apply_along_axis(lambda p: evaluate_function(p[0], p[1]), 1, np.column_stack((xs, ys)))

        # Find the best candidate in the batch
        min_idx = np.argmin(vals)
        if vals[min_idx] < best_value:
            best_value = vals[min_idx]
            best_x, best_y = xs[min_idx], ys[min_idx]
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= 200:
                break

    # ---- Local refinement (hill‑climbing) ----
    # Start with a moderate step size and reduce it gradually.
    step_size = (bounds[1] - bounds[0]) * 0.1
    for _ in range(20):  # 20 refinement iterations
        improved = False
        for dx, dy in [(step_size, 0), (-step_size, 0), (0, step_size), (0, -step_size)]:
            nx, ny = best_x + dx, best_y + dy
            if bounds[0] <= nx <= bounds[1] and bounds[0] <= ny <= bounds[1]:
                val = evaluate_function(nx, ny)
                if val < best_value:
                    best_value, best_x, best_y = val, nx, ny
                    improved = True
        if not improved:
            step_size *= 0.5  # Reduce step size if no improvement

    # Return the best result from the initial run (no extra restarts)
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
