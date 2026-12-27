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

    # Vectorised search with early stopping
    no_improve = 0
    batch_size = 50  # number of candidates per iteration
    for _ in range(iterations):
        # generate a batch of random points
        xs = np.random.uniform(bounds[0], bounds[1], batch_size)
        ys = np.random.uniform(bounds[0], bounds[1], batch_size)
        values = evaluate_function(xs, ys)

        # find best in the batch
        idx = np.argmin(values)
        if values[idx] < best_value:
            best_value = values[idx]
            best_x, best_y = xs[idx], ys[idx]
            no_improve = 0
        else:
            no_improve += 1

        # early stopping if no improvement for 20 batches
        if no_improve >= 20:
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
