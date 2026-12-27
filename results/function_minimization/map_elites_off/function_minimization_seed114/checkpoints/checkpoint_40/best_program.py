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

    # ---- Random search with early stopping ----
    no_improve = 0
    # Tighten early‑stopping to allow more exploration
    max_no_improve = 100  # stop if no improvement for 100 iterations
    for _ in range(iterations):
        # Simple random search
        x = np.random.uniform(bounds[0], bounds[1])
        y = np.random.uniform(bounds[0], bounds[1])
        value = evaluate_function(x, y)

        if value < best_value:
            best_value = value
            best_x, best_y = x, y
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= max_no_improve:
                break

    # ---- Local refinement (hill‑climbing) ----
    # Start with a moderate step size and reduce it gradually.
    step_size = (bounds[1] - bounds[0]) * 0.1
    for _ in range(20):  # 20 refinement iterations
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

    # ---- Optional gradient‑descent refinement ----
    # Numerical gradient estimation to accelerate convergence.
    eps = 1e-5
    learning_rate = 0.02
    for _ in range(20):  # 20 gradient steps
        grad_x = (evaluate_function(best_x + eps, best_y) - evaluate_function(best_x - eps, best_y)) / (2 * eps)
        grad_y = (evaluate_function(best_x, best_y + eps) - evaluate_function(best_x, best_y - eps)) / (2 * eps)
        new_x = best_x - learning_rate * grad_x
        new_y = best_y - learning_rate * grad_y
        # Clip to bounds
        new_x = np.clip(new_x, bounds[0], bounds[1])
        new_y = np.clip(new_y, bounds[0], bounds[1])
        new_val = evaluate_function(new_x, new_y)
        if new_val < best_value:
            best_value, best_x, best_y = new_val, new_x, new_y
        else:
            break  # stop if no improvement

    # ---- Small random perturbation to escape shallow minima ----
    for _ in range(5):
        perturb_x = np.random.normal(0, step_size * 0.5)
        perturb_y = np.random.normal(0, step_size * 0.5)
        nx, ny = best_x + perturb_x, best_y + perturb_y
        nx = np.clip(nx, bounds[0], bounds[1])
        ny = np.clip(ny, bounds[0], bounds[1])
        val = evaluate_function(nx, ny)
        if val < best_value:
            best_value, best_x, best_y = val, nx, ny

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
