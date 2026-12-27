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
    # Use a NumPy random generator for better randomness and reproducibility
    rng = np.random.default_rng()
    best_x = rng.uniform(bounds[0], bounds[1])
    best_y = rng.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    for _ in range(iterations):
        # Simple random search
        x = rng.uniform(bounds[0], bounds[1])
        y = rng.uniform(bounds[0], bounds[1])
        value = evaluate_function(x, y)

        if value < best_value:
            best_value = value
            best_x, best_y = x, y

    # ---- NEW HILL‑CLIMBING STEP ----
    # After the random search, refine the best point by exploring its neighbourhood.
    # Use a simple simulated‑annealing style update with a decreasing step size.
    # --- Enhanced hill‑climbing with simulated annealing and early stopping ---
    step_size = (bounds[1] - bounds[0]) / 10.0  # initial perturbation magnitude
    temperature = 1.0  # initial temperature for Metropolis
    no_improve = 0  # counter for early stopping
    for _ in range(200):  # small local search loop
        # Vectorised perturbation of 20 candidates
        perturb = rng.uniform(-step_size, step_size, size=(20, 2))
        cand = np.vstack((best_x, best_y)).T + perturb
        cand[:, 0] = np.clip(cand[:, 0], bounds[0], bounds[1])
        cand[:, 1] = np.clip(cand[:, 1], bounds[0], bounds[1])
        cand_vals = evaluate_function(cand[:, 0], cand[:, 1])

        # Find the best candidate among the batch
        best_idx = np.argmin(cand_vals)
        best_candidate = cand[best_idx]
        best_candidate_value = cand_vals[best_idx]

        # Metropolis acceptance criterion
        if best_candidate_value < best_value or rng.random() < np.exp((best_value - best_candidate_value) / temperature):
            best_value, best_x, best_y = best_candidate_value, best_candidate[0], best_candidate[1]
            no_improve = 0  # reset counter on improvement
        else:
            no_improve += 1
        if no_improve >= 50:  # early‑stop if no progress for 50 iterations
            break

        # Reduce step size and temperature gradually
        step_size *= 0.95
        temperature *= 0.95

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
