# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5), seed=None, batch_size=20):
    """
    Random search with optional batch size (default 20).  
    After the search, a small hill‑climbing refinement is applied.
    """
    rng = np.random.default_rng(seed)

    # Random starting point
    best_x = rng.uniform(bounds[0], bounds[1])
    best_y = rng.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    # Main search loop
    for _ in range(iterations):
        xs = rng.uniform(bounds[0], bounds[1], size=batch_size)
        ys = rng.uniform(bounds[0], bounds[1], size=batch_size)
        values = evaluate_function(xs, ys)
        min_idx = np.argmin(values)
        if values[min_idx] < best_value:
            best_value = values[min_idx]
            best_x, best_y = xs[min_idx], ys[min_idx]

    # Hill‑climbing refinement
    for _ in range(20):
        cand_x = best_x + rng.normal(scale=0.1)
        cand_y = best_y + rng.normal(scale=0.1)
        cand_x = np.clip(cand_x, bounds[0], bounds[1])
        cand_y = np.clip(cand_y, bounds[0], bounds[1])
        cand_val = evaluate_function(cand_x, cand_y)
        if cand_val < best_value:
            best_value = cand_val
            best_x, best_y = cand_x, cand_y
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
