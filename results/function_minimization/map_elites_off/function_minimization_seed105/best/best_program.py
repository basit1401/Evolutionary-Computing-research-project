# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5), seed=None):
    """
    A simple simulated‑annealing search algorithm.
    The algorithm starts from a random point and explores the space by
    accepting worse solutions with a probability that decreases over time.
    This helps escape local minima and often finds a better global minimum
    than plain random search.

    Args:
        iterations: Number of iterations to run
        bounds: Bounds for the search space (min, max)
        seed: Optional seed for reproducibility

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    rng = np.random.default_rng(seed)

    # Initial solution
    best_x = rng.uniform(bounds[0], bounds[1])
    best_y = rng.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    # Temperature schedule (geometric cooling)
    T0 = 1.0
    alpha = 0.99             # slower cooling improves exploration
    T = T0

    # Parameters for local perturbation and early stopping
    step_size = 1.0          # larger step size helps escape local minima
    no_improve_limit = 200   # allow more iterations before early stopping
    no_improve_counter = 0

    for _ in range(iterations):
        # Batch proposal: generate 10 candidates around current best
        xs = rng.normal(best_x, step_size, size=10)
        ys = rng.normal(best_y, step_size, size=10)
        # Clamp to bounds
        xs = np.clip(xs, bounds[0], bounds[1])
        ys = np.clip(ys, bounds[0], bounds[1])
        # Evaluate all candidates
        values = np.vectorize(evaluate_function)(xs, ys)

        # Find the best candidate in the batch
        min_idx = np.argmin(values)
        best_candidate_value = values[min_idx]
        best_candidate_x = xs[min_idx]
        best_candidate_y = ys[min_idx]

        # Acceptance criterion for the best candidate
        if best_candidate_value < best_value or rng.random() < np.exp((best_value - best_candidate_value) / T):
            best_value = best_candidate_value
            best_x, best_y = best_candidate_x, best_candidate_y
            no_improve_counter = 0
        else:
            no_improve_counter += 1

        # Cool down with the defined alpha
        T *= alpha

        # Early stopping if no improvement
        if no_improve_counter >= no_improve_limit:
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
