# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=2000, bounds=(-5, 5)):
    """
    Simulated‑annealing search that can escape local minima.
    The algorithm starts from a random point and then proposes
    neighbour moves.  Worse moves are accepted with a probability
    that decreases with the temperature, allowing the search to
    explore the landscape before converging.

    Args:
        iterations: Number of iterations (more than the simple random search)
        bounds: Tuple (min, max) defining the search domain.

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    # ----- initialise -----
    # start from a random point
    cur_x = np.random.uniform(bounds[0], bounds[1])
    cur_y = np.random.uniform(bounds[0], bounds[1])
    cur_val = evaluate_function(cur_x, cur_y)

    best_x, best_y, best_value = cur_x, cur_y, cur_val

    # temperature schedule (linear cooling)
    T_start = 1.0
    T_end   = 0.001

    for i in range(iterations):
        # linearly decreasing temperature
        T = T_start + (T_end - T_start) * (i / iterations)

        # ----- propose a neighbour -----
        # small Gaussian step around current point
        step_scale = (bounds[1] - bounds[0]) * 0.05   # 5 % of the range
        x = cur_x + np.random.normal(scale=step_scale)
        y = cur_y + np.random.normal(scale=step_scale)

        # enforce bounds
        x = np.clip(x, bounds[0], bounds[1])
        y = np.clip(y, bounds[0], bounds[1])

        val = evaluate_function(x, y)

        # ----- acceptance test -----
        # always accept improvement
        if val < cur_val:
            accept = True
        else:
            # accept worse solution with probability exp(-(Δ)/T)
            delta = val - cur_val
            accept = np.random.rand() < np.exp(-delta / max(T, 1e-12))

        if accept:
            cur_x, cur_y, cur_val = x, y, val
            # update global best
            if cur_val < best_value:
                best_x, best_y, best_value = cur_x, cur_y, cur_val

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
