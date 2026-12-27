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

    for _ in range(iterations):
        # Simple random search
        x = np.random.uniform(bounds[0], bounds[1])
        y = np.random.uniform(bounds[0], bounds[1])
        value = evaluate_function(x, y)

        if value < best_value:
            best_value = value
            best_x, best_y = x, y

    # ---- Begin local refinement (hill‑climbing / simulated annealing) ----
    # Start with a small perturbation radius
    radius = (bounds[1] - bounds[0]) * 0.1
    for _ in range(100):  # fixed number of local steps
        # Propose a new point by adding Gaussian noise
        new_x = best_x + np.random.normal(0, radius)
        new_y = best_y + np.random.normal(0, radius)
        # Keep the point inside the bounds
        new_x = np.clip(new_x, bounds[0], bounds[1])
        new_y = np.clip(new_y, bounds[0], bounds[1])
        new_value = evaluate_function(new_x, new_y)

        # Accept if better (simple hill climbing)
        if new_value < best_value:
            best_value, best_x, best_y = new_value, new_x, new_y
        # Reduce the radius gradually (cooling)
        radius *= 0.95
    # ---- End of local refinement ----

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
