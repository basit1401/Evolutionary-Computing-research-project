# EVOLVE-BLOCK-START
# Function minimization example for OpenEvolve
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5)):
    """
    A vectorised random search algorithm that evaluates many candidates in one shot
    and then performs a lightweight hill‑climbing refinement.

    Args:
        iterations: Number of random candidates to evaluate
        bounds: Bounds for the search space (min, max)

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    # --- Random search (vectorised) ---
    # Generate all candidates at once
    xs = np.random.uniform(bounds[0], bounds[1], size=iterations)
    ys = np.random.uniform(bounds[0], bounds[1], size=iterations)
    vals = np.vectorize(evaluate_function)(xs, ys)

    # Start with the best candidate from the random batch
    idx = np.argmin(vals)
    best_x, best_y, best_value = xs[idx], ys[idx], vals[idx]

    # --- Local refinement (hill‑climbing) ---
    step_size = (bounds[1] - bounds[0]) * 0.1
    for _ in range(20):  # 20 refinement iterations
        # Generate 8 neighbouring points around the current best
        offsets = np.array([
            [-step_size, 0], [step_size, 0],
            [0, -step_size], [0, step_size],
            [-step_size, -step_size], [-step_size, step_size],
            [step_size, -step_size], [step_size, step_size]
        ])
        neigh = np.column_stack((best_x + offsets[:,0], best_y + offsets[:,1]))
        neigh = np.clip(neigh, bounds[0], bounds[1])

        vals = np.apply_along_axis(lambda p: evaluate_function(p[0], p[1]), 1, neigh)
        min_idx = np.argmin(vals)
        if vals[min_idx] < best_value:
            best_value = vals[min_idx]
            best_x, best_y = neigh[min_idx]
        else:
            # Reduce step size if no improvement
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
