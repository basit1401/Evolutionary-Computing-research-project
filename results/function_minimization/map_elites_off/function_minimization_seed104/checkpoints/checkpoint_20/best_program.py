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

    # Vectorised random search with early stopping
    no_improve = 0
    for _ in range(iterations):
        # Sample a batch of points
        # Sample a batch of points
        xs = np.random.uniform(bounds[0], bounds[1], size=50)
        ys = np.random.uniform(bounds[0], bounds[1], size=50)
        # Evaluate each point in the batch using a simple loop
        vals = np.empty(50)
        for i in range(50):
            vals[i] = evaluate_function(xs[i], ys[i])

        # Find the best in this batch
        idx = np.argmin(vals)
        if vals[idx] < best_value:
            best_value = vals[idx]
            best_x, best_y = xs[idx], ys[idx]
            no_improve = 0          # reset counter on improvement
        else:
            no_improve += 1
        # Stop if no improvement for 100 consecutive batches
        if no_improve >= 100:
            break

# Removed the erroneous block that referenced an undefined variable

    # ---- Local refinement (simple hill‑climbing) ----
    step_size = (bounds[1] - bounds[0]) * 0.1
    for _ in range(20):  # increased refinement iterations for better convergence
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
            # If no improvement in the last 3 refinement steps, stop early
            if _ > 5 and step_size < 1e-4:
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
