# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=2000, bounds=(-5, 5), refinement_iters=30):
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

    # Vectorized random search: evaluate many candidates in one shot
    no_improve = 0
    for _ in range(iterations):
        # Generate a batch of random points
        xs = np.random.uniform(bounds[0], bounds[1], size=50)
        ys = np.random.uniform(bounds[0], bounds[1], size=50)
        values = evaluate_function(xs, ys)

        # Find the best candidate in the batch
        min_idx = np.argmin(values)
        if values[min_idx] < best_value:
            best_value = values[min_idx]
            best_x, best_y = xs[min_idx], ys[min_idx]
            no_improve = 0
        else:
            no_improve += 1

        # Early‑stop if no improvement for 30 iterations
        if no_improve >= 30:
            break

    # ---- Local refinement (hill‑climbing) ----
    # Start with a moderate step size and reduce it gradually.
    step_size = (bounds[1] - bounds[0]) * 0.1
    for _ in range(refinement_iters):  # more refinement iterations
        improved = False
        # Randomly perturb step size to escape flat regions
        perturbed_step = step_size * (0.8 + 0.4 * np.random.rand())
        for dx, dy in [(perturbed_step, 0), (-perturbed_step, 0), (0, perturbed_step), (0, -perturbed_step)]:
            nx, ny = best_x + dx, best_y + dy
            if bounds[0] <= nx <= bounds[1] and bounds[0] <= ny <= bounds[1]:
                val = evaluate_function(nx, ny)
                if val < best_value:
                    best_value, best_x, best_y = val, nx, ny
                    improved = True
        if not improved:
            step_size *= 0.5  # Reduce step size if no improvement

    # Random‑restart loop for diversity
    best_overall = (best_x, best_y, best_value)
    for _ in range(2):  # two additional restarts
        # Re‑initialize
        best_x = np.random.uniform(bounds[0], bounds[1])
        best_y = np.random.uniform(bounds[0], bounds[1])
        best_value = evaluate_function(best_x, best_y)

        # Repeat the same search and refinement
        no_improve = 0
        for _ in range(iterations):
            xs = np.random.uniform(bounds[0], bounds[1], size=50)
            ys = np.random.uniform(bounds[0], bounds[1], size=50)
            values = evaluate_function(xs, ys)
            min_idx = np.argmin(values)
            if values[min_idx] < best_value:
                best_value = values[min_idx]
                best_x, best_y = xs[min_idx], ys[min_idx]
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= 30:
                break

        step_size = (bounds[1] - bounds[0]) * 0.1
        for _ in range(refinement_iters):
            perturbed_step = step_size * (0.8 + 0.4 * np.random.rand())
            for dx, dy in [(perturbed_step, 0), (-perturbed_step, 0),
                           (0, perturbed_step), (0, -perturbed_step)]:
                nx, ny = best_x + dx, best_y + dy
                if bounds[0] <= nx <= bounds[1] and bounds[0] <= ny <= bounds[1]:
                    val = evaluate_function(nx, ny)
                    if val < best_value:
                        best_value, best_x, best_y = val, nx, ny
            if best_value < best_overall[2]:
                best_overall = (best_x, best_y, best_value)
    return best_overall[0], best_overall[1], best_overall[2]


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
