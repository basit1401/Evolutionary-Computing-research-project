# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=2000, bounds=(-5, 5), seed=None):
    """
    A simple random search algorithm that often gets stuck in local minima.

    Args:
        iterations: Number of iterations to run
        bounds: Bounds for the search space (min, max)

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    # Optional deterministic behaviour
    if seed is not None:
        np.random.seed(seed)
    # Ensure reproducible candidate arrays when seed is set
    np.random.seed(seed)
    # Initialize with a random point
    best_x = np.random.uniform(bounds[0], bounds[1])
    best_y = np.random.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    # Vectorized random search – much faster and shorter
    cand_x = np.random.uniform(bounds[0], bounds[1], size=iterations//2)
    cand_y = np.random.uniform(bounds[0], bounds[1], size=iterations//2)
    cand_values = evaluate_function(cand_x, cand_y)
    idx = np.argmin(cand_values)
    best_x, best_y, best_value = cand_x[idx], cand_y[idx], cand_values[idx]

    # ---- NEW HILL‑CLIMBING STEP ----
    # After the random search, refine the best point by exploring its neighbourhood.
    # Use a simple simulated‑annealing style update with a decreasing step size.
    step_size = (bounds[1] - bounds[0]) / 10.0  # initial perturbation magnitude
    for _ in range(400):  # extended local search loop
        # Perturb current best point
        nx = best_x + np.random.uniform(-step_size, step_size)
        ny = best_y + np.random.uniform(-step_size, step_size)
        # Keep within bounds
        nx = np.clip(nx, bounds[0], bounds[1])
        ny = np.clip(ny, bounds[0], bounds[1])
        nvalue = evaluate_function(nx, ny)

        # Accept if better (simulated annealing without temperature)
        if nvalue < best_value:
            best_value, best_x, best_y = nvalue, nx, ny

        # Reduce step size gradually
        step_size *= 0.95

    # Optional Nelder‑Mead refinement (requires scipy)
    try:
        from scipy.optimize import minimize
        res = minimize(lambda vec: evaluate_function(vec[0], vec[1]),
                       x0=[best_x, best_y],
                       bounds=[bounds, bounds],
                       method='Nelder-Mead',
                       options={'maxiter': 200, 'disp': False})
        if res.fun < best_value:
            best_x, best_y, best_value = res.x[0], res.x[1], res.fun
    except Exception:
        # scipy not available – skip
        pass

    return best_x, best_y, best_value


# EVOLVE-BLOCK-END


# This part remains fixed (not evolved)
def evaluate_function(x, y):
    """The complex function we're trying to minimize – works with scalars or arrays"""
    return np.sin(x) * np.cos(y) + np.sin(x * y) + (x**2 + y**2) / 20


def run_search():
    x, y, value = search_algorithm()
    return x, y, value


if __name__ == "__main__":
    x, y, value = run_search()
    print(f"Found minimum at ({x}, {y}) with value {value}")
