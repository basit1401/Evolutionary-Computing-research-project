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

    # ----------- random exploration phase -----------
    no_improve = 0               # counts iterations without improvement
    for i in range(iterations):
        # Simple random search
        x = np.random.uniform(bounds[0], bounds[1])
        y = np.random.uniform(bounds[0], bounds[1])
        value = evaluate_function(x, y)

        if value < best_value:
            best_value = value
            best_x, best_y = x, y
            no_improve = 0        # reset counter on improvement
        else:
            no_improve += 1

        # early‑stop if we have gone a long time without improvement
        if no_improve >= 200:    # 200 consecutive non‑improving draws → stop early
            break

    # ----------- cheap local refinement -----------
    # after the random phase we take a few small Gaussian steps
    # around the current best point to try to escape a shallow local minimum.
    for _ in range(30):
        step = np.random.normal(scale=0.3, size=2)   # smaller steps than the original random draw
        cand_x = np.clip(best_x + step[0], *bounds)
        cand_y = np.clip(best_y + step[1], *bounds)
        cand_val = evaluate_function(cand_x, cand_y)
        if cand_val < best_value:
            best_x, best_y, best_value = cand_x, cand_y, cand_val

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
