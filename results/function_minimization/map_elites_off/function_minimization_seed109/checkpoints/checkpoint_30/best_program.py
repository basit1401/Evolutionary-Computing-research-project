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

    # Vectorised batch random search – evaluate many points at once
    # This is faster and explores the space more densely.
    # For very small iteration counts we fall back to the original loop.
    if iterations > 100:
        xs = np.random.uniform(bounds[0], bounds[1], size=iterations)
        ys = np.random.uniform(bounds[0], bounds[1], size=iterations)
        values = evaluate_function(xs, ys)
        min_idx = np.argmin(values)
        if values[min_idx] < best_value:
            best_value = values[min_idx]
            best_x, best_y = xs[min_idx], ys[min_idx]
    else:
        for _ in range(iterations):
            x = np.random.uniform(bounds[0], bounds[1])
            y = np.random.uniform(bounds[0], bounds[1])
            value = evaluate_function(x, y)
            if value < best_value:
                best_value = value
                best_x, best_y = x, y

    # ---- Local refinement (hill‑climbing) ----
    # Start with a moderate step size and reduce it gradually.
    step_size = (bounds[1] - bounds[0]) * 0.1
    # --- Local refinement (hill‑climbing) ---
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

    # --- Simulated‑annealing escape steps ---
    temp = step_size  # use current step size as initial temperature
    for _ in range(10):  # 10 SA iterations
        # Random perturbation
        nx = best_x + np.random.uniform(-temp, temp)
        ny = best_y + np.random.uniform(-temp, temp)
        if bounds[0] <= nx <= bounds[1] and bounds[0] <= ny <= bounds[1]:
            val = evaluate_function(nx, ny)
            # Acceptance probability (Metropolis criterion)
            if val < best_value or np.random.rand() < np.exp((best_value - val) / temp):
                best_value, best_x, best_y = val, nx, ny
        temp *= 0.8  # cool down
        improved = False
        for dx, dy in [(step_size, 0), (-step_size, 0), (0, step_size), (0, -step_size)]:
            nx, ny = best_x + dx, best_y + dy
            if bounds[0] <= nx <= bounds[1] and bounds[0] <= ny <= bounds[1]:
                val = evaluate_function(nx, ny)
                if val < best_value:
                    best_value, best_x, best_y = val, nx, ny
                    improved = True
        if not improved:
            step_size *= 0.5  # Reduce step size if no improvement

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
