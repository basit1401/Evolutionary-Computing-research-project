# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5), seed=None, patience=100):
    """
    A simple random search algorithm with optional early stopping.
    Parameters
    ----------
    iterations : int
        Maximum number of iterations to run.
    bounds : tuple
        Bounds for the search space (min, max).
    seed : int or None
        Optional random seed for reproducibility.
    patience : int
        Number of consecutive non‑improving iterations before stopping early.



    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    rng = np.random.default_rng(seed)
    # Initialize with a random point
    best_x = rng.uniform(*bounds)
    best_y = rng.uniform(*bounds)
    best_value = evaluate_function(best_x, best_y)

    no_improve = 0
    batch_size = 20
    for _ in range(iterations):
        # Generate a batch of points in a single line
        xs = rng.uniform(*bounds, size=batch_size)
        ys = rng.uniform(*bounds, size=batch_size)
        # Vectorised evaluation: evaluate_function accepts array‑like inputs
        values = evaluate_function(xs, ys)

        min_idx = np.argmin(values)
        if values[min_idx] < best_value:
            best_value = values[min_idx]
            best_x, best_y = xs[min_idx], ys[min_idx]
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    # ------------------------------------------------------------------
    # Optional local refinement: hill‑climbing on the best point
    # ------------------------------------------------------------------
    # Take the best point and perform a few small perturbations to
    # potentially escape shallow local minima.  This keeps the search
    # lightweight while improving the final value.
    for _ in range(5):   # 5 local steps
        # Small Gaussian perturbation (standard deviation = 0.1)
        dx, dy = rng.normal(scale=0.1, size=2)
        # Clip using the bounds tuple for consistency
        x_local = np.clip(best_x + dx, *bounds)
        y_local = np.clip(best_y + dy, *bounds)
        value_local = evaluate_function(x_local, y_local)
        if value_local < best_value:
            best_value = value_local
            best_x, best_y = x_local, y_local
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
