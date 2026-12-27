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
    # Vectorised random search – no initial point needed
    rng = np.random.default_rng()
    samples = rng.uniform(bounds[0], bounds[1], size=(iterations, 2))
    values = (
        np.sin(samples[:, 0]) * np.cos(samples[:, 1])
        + np.sin(samples[:, 0] * samples[:, 1])
        + (samples[:, 0] ** 2 + samples[:, 1] ** 2) / 20
    )
    min_idx = np.argmin(values)
    best_x, best_y = samples[min_idx]
    best_value = values[min_idx]

    # ---- NEW HILL‑CLIMBING STEP ----
    # After the random search, refine the best point by exploring its neighbourhood.
    # Use a simple simulated‑annealing style update with a decreasing step size.
    step_size = (bounds[1] - bounds[0]) / 10.0  # initial perturbation magnitude
    no_improve = 0
    for _ in range(200):  # small local search loop
        nx = best_x + rng.uniform(-step_size, step_size)
        ny = best_y + rng.uniform(-step_size, step_size)
        nx = np.clip(nx, bounds[0], bounds[1])
        ny = np.clip(ny, bounds[0], bounds[1])
        nvalue = evaluate_function(nx, ny)

        if nvalue < best_value:
            best_value, best_x, best_y = nvalue, nx, ny
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= 50:  # stop if no improvement for 50 iterations
                break

        step_size *= 0.95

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
