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
    # --- Deterministic grid initialization ---------------------------------
    # Start with a coarse 5×5 grid search to find a good initial point
    grid_size = 5
    xs_grid = np.linspace(bounds[0], bounds[1], grid_size)
    ys_grid = np.linspace(bounds[0], bounds[1], grid_size)
    X, Y = np.meshgrid(xs_grid, ys_grid)
    values_grid = evaluate_function(X, Y)
    idx_min = np.argmin(values_grid)
    best_x, best_y = X.flat[idx_min], Y.flat[idx_min]
    best_value = values_grid.flat[idx_min]
    # -----------------------------------------------------------------------

    # --- Vectorised batch search with early stopping ---------------------------------
    no_improve = 0
    batch_size = 100  # number of candidates per batch
    for _ in range(iterations):
        # Generate a batch of random candidates
        xs = np.random.uniform(bounds[0], bounds[1], size=batch_size)
        ys = np.random.uniform(bounds[0], bounds[1], size=batch_size)
        values = evaluate_function(xs, ys)

        # Find the best candidate in the batch
        idx = np.argmin(values)
        if values[idx] < best_value:
            best_value = values[idx]
            best_x, best_y = xs[idx], ys[idx]
            no_improve = 0
        else:
            no_improve += 1

        # Early stop if no improvement for 10 batches
        if no_improve >= 10:
            break
    # -------------------------------------------------------------------------------
    # --- Local hill‑climbing refinement -----------------------------------------------
    step = 0.1  # step size for local search
    for _ in range(50):  # 50 local steps
        # Generate 8 directions around the current best point
        dirs = np.array([[1,0],[-1,0],[0,1],[0,-1],[1,1],[-1,1],[1,-1],[-1,-1]])
        xs = best_x + dirs[:,0] * step
        ys = best_y + dirs[:,1] * step
        # Clip to bounds
        xs = np.clip(xs, bounds[0], bounds[1])
        ys = np.clip(ys, bounds[0], bounds[1])
        values = evaluate_function(xs, ys)
        idx = np.argmin(values)
        if values[idx] < best_value:
            best_value = values[idx]
            best_x, best_y = xs[idx], ys[idx]
        else:
            # Reduce step size if no improvement and stop early if very small
            step *= 0.5
            if step < 1e-4 or no_improve >= 20:
                break
    # -------------------------------------------------------------------------------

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
