# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations: int = 1000, bounds: tuple = (-5, 5), seed: int | None = None, max_local_iters: int = 100) -> tuple[float, float, float]:
    """
    A simple random search algorithm that often gets stuck in local minima.

    Args:
        iterations: Number of iterations to run
        bounds: Bounds for the search space (min, max)

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    # Initialize with a random point
    best_x = np.random.uniform(bounds[0], bounds[1])
    best_y = np.random.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    # --- BATCH SEARCH WITH EARLY STOPPING ---
    rng = np.random.default_rng(seed)          # reproducible RNG with optional seed
    batch_size = 50                         # points per batch
    patience = 20                           # max consecutive non‑improving batches
    no_improve = 0
    for _ in range(iterations):
        # Generate a batch of candidate points
        xs = rng.uniform(bounds[0], bounds[1], size=batch_size)
        ys = rng.uniform(bounds[0], bounds[1], size=batch_size)
        # Vectorised evaluation
        # Vectorised evaluation using NumPy broadcasting (faster than np.vectorize)
        values = np.sin(xs) * np.cos(ys) + np.sin(xs * ys) + (xs**2 + ys**2) / 20

        # Find best in batch
        idx = np.argmin(values)
        batch_best_value = values[idx]
        batch_best_x = xs[idx]
        batch_best_y = ys[idx]

        if batch_best_value < best_value:
            best_value = batch_best_value
            best_x, best_y = batch_best_x, batch_best_y
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    # ---- NEW HILL‑CLIMBING STEP ----
    # After the random search, refine the best point by exploring its neighbourhood.
    # Use a simple simulated‑annealing style update with a decreasing step size.
    step_size = (bounds[1] - bounds[0]) / 20.0  # tighter initial perturbation
    # Vectorised small‑step hill climbing
    for _ in range(100):
        # Generate 10 perturbations at once
        perturb = rng.uniform(-step_size, step_size, size=(10, 2))
        cand_x = best_x + perturb[:, 0]
        cand_y = best_y + perturb[:, 1]
        cand_x = np.clip(cand_x, bounds[0], bounds[1])
        cand_y = np.clip(cand_y, bounds[0], bounds[1])

        cand_vals = np.sin(cand_x) * np.cos(cand_y) + np.sin(cand_x * cand_y) + (cand_x**2 + cand_y**2) / 20
        min_idx = np.argmin(cand_vals)
        if cand_vals[min_idx] < best_value:
            best_value = cand_vals[min_idx]
            best_x, best_y = cand_x[min_idx], cand_y[min_idx]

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
