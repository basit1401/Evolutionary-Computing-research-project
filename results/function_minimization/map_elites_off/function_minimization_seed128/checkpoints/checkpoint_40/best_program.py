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
    # --- Multiple random restarts with vectorised sampling ---
    # Parameters for restarts
    restarts = 5
    batch_size = 50  # number of candidates per batch

    overall_best_x, overall_best_y, overall_best_value = None, None, np.inf

    for _ in range(restarts):
        # Start from a fresh random point
        cur_x = np.random.uniform(bounds[0], bounds[1])
        cur_y = np.random.uniform(bounds[0], bounds[1])
        cur_value = evaluate_function(cur_x, cur_y)

        for _ in range(iterations):
            # Generate a batch of random candidates
            xs = np.random.uniform(bounds[0], bounds[1], size=batch_size)
            ys = np.random.uniform(bounds[0], bounds[1], size=batch_size)
            vals = np.vectorize(evaluate_function)(xs, ys)

            # Keep the best candidate in the batch
            min_idx = np.argmin(vals)
            if vals[min_idx] < cur_value:
                cur_value = vals[min_idx]
                cur_x, cur_y = xs[min_idx], ys[min_idx]

        # Update overall best if this restart succeeded better
        if cur_value < overall_best_value:
            overall_best_value, overall_best_x, overall_best_y = cur_value, cur_x, cur_y

    best_x, best_y, best_value = overall_best_x, overall_best_y, overall_best_value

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
