# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=2000, bounds=(-5, 5), seed=None):
    """
    A simple random search algorithm that often gets stuck in local minima.

    Args:
        iterations: Number of iterations to run
        bounds: Bounds for the search space (min, max)

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    # Optional reproducibility
    if seed is not None:
        np.random.seed(seed)
    # Vectorised initial random search – evaluate many candidates at once
    xs = np.random.uniform(bounds[0], bounds[1], size=iterations)
    ys = np.random.uniform(bounds[0], bounds[1], size=iterations)
    vals = evaluate_function(xs, ys)
    idx = np.argmin(vals)
    best_x, best_y, best_value = xs[idx], ys[idx], vals[idx]

    # ---- NEW HILL‑CLIMBING STEP ----
    # After the random search, refine the best point by exploring its neighbourhood.
    # Vectorised local search with a small batch of neighbours per iteration.
    step_size = (bounds[1] - bounds[0]) / 10.0  # initial perturbation magnitude
    temperature = 1.0
    batch_size = 10
    for _ in range(200):
        # Generate a batch of neighbours
        nx = best_x + np.random.uniform(-step_size, step_size, size=batch_size)
        ny = best_y + np.random.uniform(-step_size, step_size, size=batch_size)
        nx = np.clip(nx, bounds[0], bounds[1])
        ny = np.clip(ny, bounds[0], bounds[1])
        nvalues = evaluate_function(nx, ny)

        # Find the best neighbour in this batch
        best_idx = np.argmin(nvalues)
        candidate_value = nvalues[best_idx]
        candidate_x, candidate_y = nx[best_idx], ny[best_idx]

        # Metropolis acceptance rule
        if candidate_value < best_value or np.random.rand() < np.exp((best_value - candidate_value) / temperature):
            best_value, best_x, best_y = candidate_value, candidate_x, candidate_y

        # Early‑stop if no improvement in the whole batch
        if candidate_value >= best_value:
            # No better point found; reduce step size and temperature anyway
            pass

        # Decay temperature and step size
        temperature *= 0.95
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
