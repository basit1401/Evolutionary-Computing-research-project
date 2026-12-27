# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5), restarts=5):
    """
    Random search with multiple restarts and a hill‑climbing refinement.
    Each restart performs a pure random search; the best point over all
    restarts is then locally refined.

    Args:
        iterations: Number of random samples per restart
        bounds: Bounds for the search space (min, max)
        restarts: Number of independent restarts

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    # Keep track of the best result over all restarts
    global_best_value = np.inf
    global_best_x = None
    global_best_y = None

    for _ in range(restarts):
        # Random search for this restart
        best_x = np.random.uniform(bounds[0], bounds[1])
        best_y = np.random.uniform(bounds[0], bounds[1])
        best_value = evaluate_function(best_x, best_y)

        # Vectorized random search: generate all samples at once
        samples = np.random.uniform(bounds[0], bounds[1], size=(iterations, 2))
        values = np.apply_along_axis(lambda xy: evaluate_function(xy[0], xy[1]), 1, samples)

        # Identify the best sample
        idx = np.argmin(values)
        best_x, best_y = samples[idx]
        best_value = values[idx]

        # Hill‑climbing refinement
        step_size = (bounds[1] - bounds[0]) / 10.0
        for _ in range(300):  # more local steps for better refinement
            nx = best_x + np.random.uniform(-step_size, step_size)
            ny = best_y + np.random.uniform(-step_size, step_size)
            nx = np.clip(nx, bounds[0], bounds[1])
            ny = np.clip(ny, bounds[0], bounds[1])
            nvalue = evaluate_function(nx, ny)

            if nvalue < best_value:
                best_value, best_x, best_y = nvalue, nx, ny

            step_size *= 0.95

        # Update global best if this restart found a better point
        if best_value < global_best_value:
            global_best_value, global_best_x, global_best_y = (
                best_value,
                best_x,
                best_y,
            )

    return global_best_x, global_best_y, global_best_value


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
