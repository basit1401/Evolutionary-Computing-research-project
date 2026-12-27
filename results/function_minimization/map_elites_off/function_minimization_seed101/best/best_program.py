# EVOLVE-BLOCK-START
# Function minimization example for OpenEvolve
import numpy as np

# Create a single random number generator for reproducibility and speed
rng = np.random.default_rng()


def search_algorithm(iterations=1000, bounds=(-5, 5)):
    """
    A simple random search algorithm that often gets stuck in local minima.

    Args:
        iterations: Number of iterations to run
        bounds: Bounds for the search space (min, max)

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    # Initialize with a random point using the shared RNG
    best_x = rng.uniform(bounds[0], bounds[1])
    best_y = rng.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    # --- Batch random search for faster exploration ---
    eval_vec = np.vectorize(evaluate_function, otypes=[float])
    for _ in range(iterations):
        xs = rng.uniform(bounds[0], bounds[1], size=50)
        ys = rng.uniform(bounds[0], bounds[1], size=50)
        vals = eval_vec(xs, ys)

        min_idx = np.argmin(vals)
        if vals[min_idx] < best_value:
            best_value = vals[min_idx]
            best_x, best_y = xs[min_idx], ys[min_idx]

    # ---- Local refinement (hill‑climbing) ----
    step_size = (bounds[1] - bounds[0]) * 0.1
    for _ in range(20):
        improved = False
        neigh = np.array([
            [best_x + step_size, best_y],
            [best_x - step_size, best_y],
            [best_x, best_y + step_size],
            [best_x, best_y - step_size]
        ])
        neigh = np.clip(neigh, bounds[0], bounds[1])
        vals = eval_vec(neigh[:, 0], neigh[:, 1])

        min_idx = np.argmin(vals)
        if vals[min_idx] < best_value:
            best_value = vals[min_idx]
            best_x, best_y = neigh[min_idx]
            improved = True

        if not improved:
            step_size *= 0.5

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
