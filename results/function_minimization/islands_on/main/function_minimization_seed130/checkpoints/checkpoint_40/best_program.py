# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=200, bounds=(-5, 5), restarts=5, patience=100):
    """
    Random search with multiple restarts and early‑stopping.
    Each restart performs a limited number of random evaluations.
    If no improvement occurs for ``patience`` iterations, the restart stops early.

    Args:
        iterations: Number of random evaluations per restart
        bounds: Bounds for the search space (min, max)
        restarts: Number of independent restarts
        patience: Max iterations without improvement before early stopping

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    best_x, best_y, best_value = None, None, np.inf

    for _ in range(restarts):
        # Start from a fresh random point
        cur_x = np.random.uniform(bounds[0], bounds[1])
        cur_y = np.random.uniform(bounds[0], bounds[1])
        cur_val = evaluate_function(cur_x, cur_y)

        # Track progress for early stopping
        no_improve = 0

        for _ in range(iterations):
            x = np.random.uniform(bounds[0], bounds[1])
            y = np.random.uniform(bounds[0], bounds[1])
            val = evaluate_function(x, y)

            if val < cur_val:
                cur_val, cur_x, cur_y = val, x, y
                no_improve = 0
            else:
                no_improve += 1

            if no_improve >= patience:
                break  # early stop this restart

        # Keep the best across restarts
        if cur_val < best_value:
            best_x, best_y, best_value = cur_x, cur_y, cur_val

    # ---- Local refinement (hill‑climbing) ----
    step_size = (bounds[1] - bounds[0]) * 0.1
    for _ in range(20):
        improved = False
        for dx, dy in [(step_size, 0), (-step_size, 0), (0, step_size), (0, -step_size)]:
            nx, ny = best_x + dx, best_y + dy
            if bounds[0] <= nx <= bounds[1] and bounds[0] <= ny <= bounds[1]:
                val = evaluate_function(nx, ny)
                if val < best_value:
                    best_value, best_x, best_y = val, nx, ny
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
