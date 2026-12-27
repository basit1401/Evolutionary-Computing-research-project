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
    # Vectorised initial population
    # Use a smaller initial population to speed up the start
    population = np.random.uniform(bounds[0], bounds[1], size=(200, 2))
    values = np.vectorize(evaluate_function)(population[:, 0], population[:, 1])
    best_idx = np.argmin(values)
    best_x, best_y = population[best_idx]
    best_value = values[best_idx]

    # Small batch search with adaptive temperature
    no_improve = 0
    for _ in range(iterations):
        # Uniformly sample a small neighborhood around the current best
        batch = np.random.uniform(bounds[0], bounds[1], size=(10, 2))
        batch_vals = np.vectorize(evaluate_function)(batch[:, 0], batch[:, 1])
        idx = np.argmin(batch_vals)
        nx, ny, new_val = batch[idx, 0], batch[idx, 1], batch_vals[idx]
        if new_val < best_value:
            best_x, best_y, best_value = nx, ny, new_val
            no_improve = 0
        else:
            no_improve += 1
        if no_improve > 200:  # early stop if no improvement
            break

    # ----- Local refinement ----------------------------------------------------
    # A few deterministic steps to fine‑tune the best point
    step = 0.25
    for _ in range(50):
        # try moving in each cardinal direction
        for dx, dy in ((step, 0), (-step, 0), (0, step), (0, -step)):
            nx, ny = best_x + dx, best_y + dy
            nx = np.clip(nx, bounds[0], bounds[1])
            ny = np.clip(ny, bounds[0], bounds[1])
            val = evaluate_function(nx, ny)
            if val < best_value:
                best_x, best_y, best_value = nx, ny, val
        step *= 0.8  # gradually shrink the step size
    # -------------------------------------------------------------------------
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
