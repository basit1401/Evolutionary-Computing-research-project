# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5), seed=None, patience=100, batch_size=10):
    """
    Random search with optional early stopping and batch evaluation.

    Parameters
    ----------
    iterations : int
        Maximum number of iterations to run.
    bounds : tuple
        Search space bounds (min, max).
    seed : int or None
        Optional random seed for reproducibility.
    patience : int
        Number of consecutive non‑improving iterations before stopping early.
    batch_size : int
        Number of candidates evaluated per iteration.

    Returns
    -------
    Tuple[float, float, float]
        (best_x, best_y, best_value)
    """
    rng = np.random.default_rng(seed)
    # Initialize with a random point
    best_x = rng.uniform(bounds[0], bounds[1])
    best_y = rng.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    no_improve = 0
    for _ in range(iterations):
        # Batch random search
        xs = rng.uniform(bounds[0], bounds[1], size=batch_size)
        ys = rng.uniform(bounds[0], bounds[1], size=batch_size)
        # Vectorised evaluation: evaluate_function should accept array inputs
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

    # ---------- Hill‑climbing refinement ----------
    # After the random phase, do a tiny local search around the best point.
    # This only evaluates a few neighbours so it keeps the runtime low.
    for _ in range(10):  # 10 refinement steps
        # Small random perturbations
        delta = rng.normal(scale=0.05, size=2)  # step size 0.05
        new_x = np.clip(best_x + delta[0], bounds[0], bounds[1])
        new_y = np.clip(best_y + delta[1], bounds[0], bounds[1])
        new_val = evaluate_function(new_x, new_y)
        if new_val < best_value:
            best_value, best_x, best_y = new_val, new_x, new_y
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
