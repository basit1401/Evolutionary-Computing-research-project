# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5), seed=None, patience=100, batch_size=10):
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
    # Use a fixed seed if none provided to make runs reproducible
    rng = np.random.default_rng(seed if seed is not None else 42)
    # Initialize with a random point
    best_x = rng.uniform(bounds[0], bounds[1])
    best_y = rng.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    no_improve = 0
    for _ in range(iterations):
        # Batch random search
        xs = rng.uniform(bounds[0], bounds[1], size=batch_size)
        ys = rng.uniform(bounds[0], bounds[1], size=batch_size)
        # Vectorised evaluation – evaluate_function accepts array inputs
        values = evaluate_function(xs, ys)
        min_idx = np.argmin(values)
        if values[min_idx] < best_value:
            best_value = values[min_idx]
            best_x, best_y = xs[min_idx], ys[min_idx]
            no_improve = 0
        else:
            no_improve += 1
            # Increase batch size gradually when stalled
            if no_improve >= patience:
                if batch_size < 50:
                    batch_size *= 2
                no_improve = 0

    # ---------- Hill‑climbing refinement ----------
    # Vectorised local search: evaluate 10 random neighbours in one go
    # ---- Hill‑climbing refinement (more neighbours, early stop) ----
    # Evaluate 50 neighbours in one vectorised call
    neigh = rng.normal(scale=0.05, size=(50, 2))
    neigh[:, 0] = np.clip(best_x + neigh[:, 0], bounds[0], bounds[1])
    neigh[:, 1] = np.clip(best_y + neigh[:, 1], bounds[0], bounds[1])
    neigh_vals = evaluate_function(neigh[:, 0], neigh[:, 1])
    # Find the best neighbour
    best_neigh_idx = np.argmin(neigh_vals)
    best_neigh_val = neigh_vals[best_neigh_idx]
    # If improvement, adopt it
    if best_neigh_val < best_value:
        best_value, best_x, best_y = best_neigh_val, neigh[best_neigh_idx, 0], neigh[best_neigh_idx, 1]
    # Optional early stop: if no improvement after 5 attempts, break
    for _ in range(5):
        neigh = rng.normal(scale=0.05, size=(10, 2))
        neigh[:, 0] = np.clip(best_x + neigh[:, 0], bounds[0], bounds[1])
        neigh[:, 1] = np.clip(best_y + neigh[:, 1], bounds[0], bounds[1])
        neigh_vals = evaluate_function(neigh[:, 0], neigh[:, 1])
        best_local_idx = np.argmin(neigh_vals)
        best_local_val = neigh_vals[best_local_idx]
        if best_local_val < best_value:
            best_value, best_x, best_y = best_local_val, neigh[best_local_idx, 0], neigh[best_local_idx, 1]
        else:
            break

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
