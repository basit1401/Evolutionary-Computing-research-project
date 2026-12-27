# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5), restarts=5):
    """
    Simulated‑annealing with multiple restarts and adaptive step size.
    Multiple restarts help escape local minima, and the step size
    scales with the temperature to provide larger jumps early on.
    """
    overall_best = None

    for _ in range(restarts):
        # Start from a random point
        best_x = np.random.uniform(bounds[0], bounds[1])
        best_y = np.random.uniform(bounds[0], bounds[1])
        best_value = evaluate_function(best_x, best_y)

        # Temperature schedule: start high, cool gradually
        T0 = 1.0
        Tf = 1e-4
        alpha = np.exp(np.log(Tf / T0) / iterations)

        T = T0
        for _ in range(iterations):
            # Adaptive step size: larger when T is high
            step = 0.5 * np.sqrt(T / T0)
            x = best_x + np.random.normal(scale=step)
            y = best_y + np.random.normal(scale=step)

            # Keep the candidate inside the bounds
            x = np.clip(x, bounds[0], bounds[1])
            y = np.clip(y, bounds[0], bounds[1])

            value = evaluate_function(x, y)
            delta = value - best_value

            # Acceptance criterion
            if delta < 0 or np.random.rand() < np.exp(-delta / T):
                best_x, best_y, best_value = x, y, value

            T *= alpha

        # --- Begin local refinement (hill‑climb) ---
        # Small deterministic perturbations to polish the SA result
        local_steps = 50
        local_step_size = 0.05
        for _ in range(local_steps):
            # Try moving in four cardinal directions
            for dx, dy in [(local_step_size,0),(-local_step_size,0),(0,local_step_size),(0,-local_step_size)]:
                nx, ny = best_x + dx, best_y + dy
                nx = np.clip(nx, bounds[0], bounds[1])
                ny = np.clip(ny, bounds[0], bounds[1])
                nval = evaluate_function(nx, ny)
                if nval < best_value:
                    best_x, best_y, best_value = nx, ny, nval
        # --- End local refinement ---

        # Keep the best across all restarts
        if overall_best is None or best_value < overall_best[2]:
            overall_best = (best_x, best_y, best_value)

    return overall_best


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
