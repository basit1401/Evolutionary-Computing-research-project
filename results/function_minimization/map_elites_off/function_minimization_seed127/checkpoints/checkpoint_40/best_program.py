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

    # Vectorized random search
    xs = np.random.uniform(bounds[0], bounds[1], size=iterations)
    ys = np.random.uniform(bounds[0], bounds[1], size=iterations)
    vals = np.sin(xs) * np.cos(ys) + np.sin(xs * ys) + (xs**2 + ys**2) / 20
    min_idx = np.argmin(vals)
    best_x, best_y, best_value = xs[min_idx], ys[min_idx], vals[min_idx]
    # (No erroneous block – kept for clarity)

    # ---- Local refinement (hill‑climbing) ----
    # Start with a moderate step size and reduce it gradually.
    step_size = (bounds[1] - bounds[0]) * 0.1
    # --- Hill‑climbing refinement (same as before) ---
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

    # Optional simulated‑annealing jump
    for trial in range(10):
        if np.random.rand() < np.exp(-trial / 5):
            ax = np.random.uniform(bounds[0], bounds[1])
            ay = np.random.uniform(bounds[0], bounds[1])
            val = evaluate_function(ax, ay)
            if val < best_value:
                best_value, best_x, best_y = val, ax, ay
                break

    # Restart loop: if no improvement after a full hill‑climb, re‑sample
    for _ in range(3):
        if best_value > 0:  # heuristic: if still far from global minimum
            best_x = np.random.uniform(bounds[0], bounds[1])
            best_y = np.random.uniform(bounds[0], bounds[1])
            best_value = evaluate_function(best_x, best_y)
            # Re‑run hill‑climbing from the new point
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
