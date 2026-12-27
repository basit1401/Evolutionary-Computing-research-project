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

    # Vectorised random search – generate all points at once
    xs = np.random.uniform(bounds[0], bounds[1], size=iterations)
    ys = np.random.uniform(bounds[0], bounds[1], size=iterations)
    # Evaluate all points in a Python list‑comprehension (faster than np.vectorize)
    vals = np.array([evaluate_function(x, y) for x, y in zip(xs, ys)])
    idx = np.argmin(vals)
    best_x, best_y, best_value = xs[idx], ys[idx], vals[idx]

    # ---- Local refinement (hill‑climbing) ----
    step_size = (bounds[1] - bounds[0]) * 0.1
    for _ in range(20):  # fewer iterations – still enough for a good search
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
        # Early stop when step size is negligible
        if step_size < 1e-6:
            break

    # Random restarts to increase exploration diversity
    for _ in range(2):  # two additional restarts
        # Perturb current best point within bounds
        perturbed_x = np.clip(best_x + np.random.uniform(-1, 1), bounds[0], bounds[1])
        perturbed_y = np.clip(best_y + np.random.uniform(-1, 1), bounds[0], bounds[1])
        # Hill‑climb from perturbed point (reuse existing loop)
        temp_x, temp_y, temp_val = perturbed_x, perturbed_y, evaluate_function(perturbed_x, perturbed_y)
        step_size = (bounds[1] - bounds[0]) * 0.1
        for _ in range(20):
            improved = False
            for dx, dy in [(step_size, 0), (-step_size, 0), (0, step_size), (0, -step_size)]:
                nx, ny = temp_x + dx, temp_y + dy
                if bounds[0] <= nx <= bounds[1] and bounds[0] <= ny <= bounds[1]:
                    val = evaluate_function(nx, ny)
                    if val < temp_val:
                        temp_val, temp_x, temp_y = val, nx, ny
                        improved = True
            if not improved:
                step_size *= 0.5
        # Keep the overall best
        if temp_val < best_value:
            best_value, best_x, best_y = temp_val, temp_x, temp_y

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
