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
    # Seed RNG for reproducibility if a seed is provided
    # Use NumPy's Generator for reproducibility and better performance
    rng = np.random.default_rng(seed)
    # Initialize with a random point
    best_x = np.random.uniform(bounds[0], bounds[1])
    best_y = np.random.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    # Vectorised random search: generate many candidates at once
    # 10 times the number of iterations to keep the overall workload similar
    batch_size = 10
    for _ in range(iterations // batch_size):
        xs = rng.uniform(bounds[0], bounds[1], size=batch_size)
        ys = rng.uniform(bounds[0], bounds[1], size=batch_size)
        values = evaluate_function(xs, ys)

        # Find the best in this batch
        idx = np.argmin(values)
        if values[idx] < best_value:
            best_value, best_x, best_y = values[idx], xs[idx], ys[idx]

    # ---- NEW HILL‑CLIMBING STEP ----
    # After the random search, refine the best point by exploring its neighbourhood.
    # Use a simple simulated‑annealing style update with a decreasing step size.
    step_size = (bounds[1] - bounds[0]) / 10.0  # initial perturbation magnitude
    # Small local search loop with early‑stop
    no_improve = 0
    for _ in range(200):
        # Perturb current best point
        nx = best_x + np.random.uniform(-step_size, step_size)
        ny = best_y + np.random.uniform(-step_size, step_size)
        # Keep within bounds
        nx = np.clip(nx, bounds[0], bounds[1])
        ny = np.clip(ny, bounds[0], bounds[1])
        nvalue = evaluate_function(nx, ny)

        # Accept if better (simulated annealing without temperature)
        if nvalue < best_value:
            best_value, best_x, best_y = nvalue, nx, ny
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= 50:  # stop if no improvement for 50 iterations
                break

        # Reduce step size gradually
        step_size *= 0.95

    # ---- PATTERN SEARCH REFINE ----
    # After the local hill‑climbing, perform a small pattern search to fine‑tune the result.
    pattern_step = step_size  # start with the last used step size
    for _ in range(20):
        # Generate candidate moves along +x, -x, +y, -y
        candidates = np.array([
            [best_x + pattern_step, best_y],
            [best_x - pattern_step, best_y],
            [best_x, best_y + pattern_step],
            [best_x, best_y - pattern_step]
        ])
        # Clip to bounds
        candidates = np.clip(candidates, bounds[0], bounds[1])
        values = evaluate_function(candidates[:, 0], candidates[:, 1])

        # Update if any candidate improves the solution
        idx = np.argmin(values)
        if values[idx] < best_value:
            best_value = values[idx]
            best_x, best_y = candidates[idx]
        # Shrink the step size for finer search
        pattern_step *= 0.5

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
