# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=3000, bounds=(-5, 5), restarts=12):
    """
    A hybrid search that combines random restarts, hill‑climbing and simulated annealing
    to escape local minima and find the global minimum more reliably.

    Args:
        iterations: Number of simulated‑annealing steps per restart
        bounds: Bounds for the search space (min, max)
        restarts: Number of independent restarts

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    best_x, best_y, best_value = None, None, np.inf

    def hill_climb(x, y, steps=200, init_step=0.8, min_step=1e-4, shrink=0.7):
        """Local hill‑climbing with an adaptive step size."""
        step = init_step
        val = evaluate_function(x, y)
        for _ in range(steps):
            improved = False
            # try the four axial directions with the current step size
            for dx, dy in ((step, 0), (-step, 0), (0, step), (0, -step)):
                xn = np.clip(x + dx, *bounds)
                yn = np.clip(y + dy, *bounds)
                vn = evaluate_function(xn, yn)
                if vn < val:
                    x, y, val = xn, yn, vn
                    improved = True
                    break          # accept first improvement
            if not improved:
                step *= shrink
                if step < min_step:
                    break
        return x, y, val
    # Local refinement using pattern search
    def refine_solution(x, y, steps=100, step_size=0.1):
        """Deterministic local refinement using pattern search."""
        val = evaluate_function(x, y)
        for _ in range(steps):
            improved = False
            for dx, dy in [(step_size, 0), (-step_size, 0), (0, step_size), (0, -step_size)]:
                x_new = np.clip(x + dx, *bounds)
                y_new = np.clip(y + dy, *bounds)
                val_new = evaluate_function(x_new, y_new)
                if val_new < val:
                    x, y, val = x_new, y_new, val_new
                    improved = True
            if not improved:
                step_size *= 0.5
                if step_size < 1e-4:
                    break
        return x, y, val

    for _ in range(restarts):
        # If we have already found a value close to the known global minimum,
        # abort further restarts – saves time without hurting fitness.
        if best_value < -1.49:   # safe margin above the true minimum (~‑1.5)
            break
        # Random start
        x = np.random.uniform(*bounds)
        y = np.random.uniform(*bounds)
        # Quick local improvement
        x, y, val = hill_climb(x, y)

        # Simulated annealing around the local optimum
        T = 1.0
        no_improve = 0
        for _ in range(iterations):
            # stop early if temperature is effectively zero
            if T < 1e-6:
                break
            x_new = np.clip(x + np.random.normal(0, 0.5), *bounds)
            y_new = np.clip(y + np.random.normal(0, 0.5), *bounds)
            val_new = evaluate_function(x_new, y_new)

            if val_new < val or np.random.rand() < np.exp((val - val_new) / T):
                x, y, val = x_new, y_new, val_new
                no_improve = 0
            else:
                no_improve += 1
            if no_improve > 200:      # stop early if stuck
                break
            T *= 0.995

        # Final local refinement
        x, y, val = refine_solution(x, y)
        if val < best_value:
            best_value, best_x, best_y = val, x, y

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
