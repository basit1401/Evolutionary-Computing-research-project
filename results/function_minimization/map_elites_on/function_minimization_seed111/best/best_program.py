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
    # Initialize with a random point
    best_x = np.random.uniform(bounds[0], bounds[1])
    best_y = np.random.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    # Vectorised random search – evaluate a batch of points at once
    batch_size = 100  # number of points per batch
    no_improve = 0   # counter for early‑stop
    # Allow more batches before giving up on random search
    for _ in range(iterations // batch_size):
        xs = np.random.uniform(bounds[0], bounds[1], size=batch_size)
        ys = np.random.uniform(bounds[0], bounds[1], size=batch_size)
        vals = evaluate_function(xs, ys)  # vectorised evaluation

        idx = np.argmin(vals)
        if vals[idx] < best_value:
            best_value = vals[idx]
            best_x, best_y = xs[idx], ys[idx]
            no_improve = 0
        else:
            no_improve += 1

        # Early‑stop if no improvement for 5 consecutive batches
        if no_improve >= 10:  # relaxed threshold for longer runs
            break

    # Store the best value before refinement to detect stagnation
    init_best_value = best_value
    # ---- Local refinement (hill‑climbing) ----
    # Start with a moderate step size and reduce it gradually.
    step_size = (bounds[1] - bounds[0]) * 0.1
    for _ in range(20):  # 20 refinement iterations
        improved = False
        for dx, dy in [(step_size, 0), (-step_size, 0), (0, step_size), (0, -step_size)]:
            nx, ny = best_x + dx, best_y + dy
            if bounds[0] <= nx <= bounds[1] and bounds[0] <= ny <= bounds[1]:
                val = evaluate_function(nx, ny)
                if val < best_value:
                    best_value, best_x, best_y = val, nx, ny
                    improved = True
        if not improved:
            step_size *= 0.25  # Reduce step size more aggressively

        # Break if step size is negligible
        if step_size < 1e-4:
            break
    # Random restart if no improvement during refinement
    if best_value == init_best_value:
        best_x = np.random.uniform(bounds[0], bounds[1])
        best_y = np.random.uniform(bounds[0], bounds[1])
        best_value = evaluate_function(best_x, best_y)
    # Small random perturbation to escape shallow local minima
    best_x += np.random.uniform(-step_size, step_size)
    best_y += np.random.uniform(-step_size, step_size)
    best_value = evaluate_function(best_x, best_y)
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
