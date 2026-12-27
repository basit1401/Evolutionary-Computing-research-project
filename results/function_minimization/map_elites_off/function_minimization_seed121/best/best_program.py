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
    # No explicit initialisation needed – vectorised search below will find the best point

    # --- Vectorised random search (fast & more diverse) ---
    xs = np.random.uniform(bounds[0], bounds[1], size=iterations)
    ys = np.random.uniform(bounds[0], bounds[1], size=iterations)
    vals = evaluate_function(xs, ys)
    idx = np.argmin(vals)
    best_value, best_x, best_y = vals[idx], xs[idx], ys[idx]

    # ---- NEW HILL‑CLIMBING STEP ----
    # After the random search, refine the best point by exploring its neighbourhood.
    # Use a vectorised Metropolis hill‑climb for better exploration.
    step_size = (bounds[1] - bounds[0]) / 10.0  # initial perturbation magnitude
    temperature = 1.0
    no_improve = 0
    for _ in range(200):
        # Generate a batch of candidates (vectorised)
        nx = best_x + np.random.uniform(-step_size, step_size, size=50)
        ny = best_y + np.random.uniform(-step_size, step_size, size=50)
        nx = np.clip(nx, bounds[0], bounds[1])
        ny = np.clip(ny, bounds[0], bounds[1])
        nvalues = evaluate_function(nx, ny)

        # Find the best candidate in the batch
        best_idx = np.argmin(nvalues)
        best_candidate_value = nvalues[best_idx]
        best_candidate_x = nx[best_idx]
        best_candidate_y = ny[best_idx]

        # Metropolis criterion applied to the best candidate
        if best_candidate_value < best_value or np.random.rand() < np.exp((best_value - best_candidate_value) / temperature):
            best_value, best_x, best_y = best_candidate_value, best_candidate_x, best_candidate_y
            no_improve = 0
        else:
            no_improve += 1
            if no_improve > 20:  # stricter early stop
                break

        step_size *= 0.90  # faster cooling of step size
        temperature *= 0.90  # faster temperature decay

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
