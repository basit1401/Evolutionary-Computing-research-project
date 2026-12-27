# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5), patience=100, seed=None):
    """
    A robust random search with early stopping, hill‑climbing refinement, and
    random restarts to escape local minima.

    Parameters
    ----------
    iterations : int
        Maximum number of random samples to evaluate.
    bounds : tuple
        Search space bounds (min, max).
    patience : int
        Stop if no improvement after this many consecutive samples.
    seed : int or None
        Optional seed for reproducibility.

    Returns
    -------
    Tuple[float, float, float]
        Best (x, y) coordinates and the corresponding function value.
    """
    rng = np.random.default_rng(seed)

    # Initial random guess
    best_x = rng.uniform(bounds[0], bounds[1])
    best_y = rng.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    # Full‑budget random search (no early stopping)
    for _ in range(iterations):
        # Evaluate a small batch of candidates to increase exploration
        cand = rng.uniform(bounds[0], bounds[1], size=(5, 2))
        vals = np.apply_along_axis(lambda xy: evaluate_function(*xy), 1, cand)
        min_idx = np.argmin(vals)
        if vals[min_idx] < best_value:
            best_value = vals[min_idx]
            best_x, best_y = cand[min_idx]

    # Small hill‑climbing refinement
    step = (bounds[1] - bounds[0]) * 0.02
    # Increase hill‑climbing iterations for deeper local search
    for _ in range(200):
        cand_x = best_x + rng.uniform(-step, step)
        cand_y = best_y + rng.uniform(-step, step)
        cand_val = evaluate_function(cand_x, cand_y)
        if cand_val < best_value:
            best_value, best_x, best_y = cand_val, cand_x, cand_y
        step *= 0.95

    # Random restarts to increase diversity
    # More random restarts to enhance diversity
    restarts = 4
    for _ in range(restarts):
        rand_x, rand_y = rng.uniform(bounds[0], bounds[1], size=2)
        rand_val = evaluate_function(rand_x, rand_y)
        if rand_val < best_value:
            best_value, best_x, best_y = rand_val, rand_x, rand_y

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
