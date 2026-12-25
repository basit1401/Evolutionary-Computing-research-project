# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=2000, bounds=(-5, 5)):
    """
    Simulated‑annealing search that can escape local minima.
    The algorithm starts from a random point and iteratively proposes
    small perturbations.  Worse solutions are occasionally accepted
    depending on a decreasing temperature schedule, allowing the
    search to explore the landscape more thoroughly.

    Args:
        iterations: Number of iterations to run (default 2000)
        bounds: Tuple (min, max) defining the search space

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    # ----- initialise -----
    # start from a random point inside the bounds
    best_x = np.random.uniform(bounds[0], bounds[1])
    best_y = np.random.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    # current state (will move around)
    cur_x, cur_y = best_x, best_y
    cur_value = best_value

    # temperature schedule (exponential decay with a safe lower bound)
    T0 = 1.0               # initial temperature
    Tf = 1e-3              # final temperature (minimum temperature)
    # Use a slower exponential decay so the temperature stays higher longer.
    # This mirrors the schedule that gave the best‑performing program.
    decay = 0.9995

    # start with a larger step scale and shrink it together with temperature
    step_scale0 = 1.5      # initial step size (allows global jumps)
    step_scale_min = 0.05 # final step size (fine‑grained search)

    T = T0

    # ----- early‑stop bookkeeping -----
    no_improve_cnt = 0
    patience = int(iterations * 0.03)   # stop if no improvement for ~3 % of the run

    for i in range(iterations):
        # ----- adapt step size according to temperature -----
        # linearly interpolate between the initial and minimum step scale
        step_scale = step_scale_min + (step_scale0 - step_scale_min) * (T - Tf) / (T0 - Tf)

        # ----- propose a new point -----
        # Gaussian step centred at the current point
        x = np.random.normal(cur_x, step_scale)
        y = np.random.normal(cur_y, step_scale)

        # ----- occasional random restart (every ~10% of iterations) -----
        if np.random.rand() < 0.1 / iterations:   # roughly one restart per 10% of the run
            xr = np.random.uniform(bounds[0], bounds[1])
            yr = np.random.uniform(bounds[0], bounds[1])
            vr = evaluate_function(xr, yr)
            # accept the restart only if it improves the current state
            if vr < cur_value or np.random.rand() < np.exp(-(vr - cur_value) / max(T, 1e-12)):
                x, y, cur_value = xr, yr, vr

        # enforce bounds
        x = np.clip(x, bounds[0], bounds[1])
        y = np.clip(y, bounds[0], bounds[1])

        value = evaluate_function(x, y)

        # ----- acceptance test -----
        delta = value - cur_value
        if delta < 0 or np.random.rand() < np.exp(-delta / max(T, 1e-12)):
            # accept the new state
            cur_x, cur_y, cur_value = x, y, value

            # keep track of the best ever seen
            if cur_value < best_value:
                best_x, best_y, best_value = cur_x, cur_y, cur_value

        # ----- cool down -----
        T = max(T * decay, Tf)   # keep temperature above Tf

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
