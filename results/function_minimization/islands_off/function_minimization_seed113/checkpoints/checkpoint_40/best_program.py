# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5), seed=None, patience=100):
    """
    A simple random search algorithm that often gets stuck in local minima.

    Args:
        iterations: Number of iterations to run
        bounds: Bounds for the search space (min, max)

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    # Initialise RNG for reproducibility
    rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()

    # Start with a random point
    best_x = rng.uniform(bounds[0], bounds[1])
    best_y = rng.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    # Vectorised batch search – evaluate many candidates per iteration
    batch_size = 50
    no_improve = 0
    for _ in range(iterations):
        xs = rng.uniform(bounds[0], bounds[1], size=batch_size)
        ys = rng.uniform(bounds[0], bounds[1], size=batch_size)
        values = np.vectorize(evaluate_function)(xs, ys)

        idx = np.argmin(values)
        if values[idx] < best_value:
            best_value = values[idx]
            best_x, best_y = xs[idx], ys[idx]
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    # ---------- Hill‑climbing refinement ----------
    step = (bounds[1] - bounds[0]) / 30.0
    for _ in range(15):
        for dx in (-step, 0, step):
            for dy in (-step, 0, step):
                nx, ny = best_x + dx, best_y + dy
                if bounds[0] <= nx <= bounds[1] and bounds[0] <= ny <= bounds[1]:
                    nvalue = evaluate_function(nx, ny)
                    if nvalue < best_value:
                        best_value, best_x, best_y = nvalue, nx, ny

    return best_x, best_y, best_value


# EVOLVE-BLOCK-END


# This part remains fixed (not evolved)
def evaluate_function(x, y):
    """The complex function we're trying to minimize"""
    return np.sin(x) * np.cos(y) + np.sin(x * y) + (x**2 + y**2) / 20


def run_search(restarts=5):
    """
    Run several independent random searches and keep the best result.

    Parameters
    ----------
    restarts : int, optional
        Number of independent restarts. Default is 5.

    Returns
    -------
    tuple
        (best_x, best_y, best_value) from the best restart.
    """
    best = None
    for _ in range(restarts):
        x, y, value = search_algorithm()
        if best is None or value < best[2]:
            best = (x, y, value)
    return best


if __name__ == "__main__":
    x, y, value = run_search()
    print(f"Found minimum at ({x:.4f}, {y:.4f}) with value {value:.4f}")
