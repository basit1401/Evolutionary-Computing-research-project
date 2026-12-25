# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5)):
    """
    Random search with early‑stop and a brief Gaussian refinement phase.

    Args:
        iterations: Maximum number of random draws
        bounds: Search space limits (min, max)

    Returns:
        (best_x, best_y, best_value) – the best point found.
    """
    # Initialize with a random point
    best_x = np.random.uniform(bounds[0], bounds[1])
    best_y = np.random.uniform(bounds[0], bounds[1])
    best_value = evaluate_function(best_x, best_y)

    # ----------- random exploration phase (vectorised) -----------
    # patience scales with the total budget so larger runs get more chances
    patience = max(200, iterations // 5)
    no_improve = 0                     # counts consecutive non‑improving batches
    batch_size = 20                    # evaluate many points at once

    for i in range(0, iterations, batch_size):
        # draw a batch of random points
        xs = np.random.uniform(bounds[0], bounds[1], size=batch_size)
        ys = np.random.uniform(bounds[0], bounds[1], size=batch_size)

        # vectorised evaluation of the whole batch
        vals = evaluate_function(xs, ys)

        # keep the best point from this batch
        batch_min_idx = np.argmin(vals)
        batch_best_val = vals[batch_min_idx]
        batch_best_x = xs[batch_min_idx]
        batch_best_y = ys[batch_min_idx]

        if batch_best_val < best_value:
            best_value = batch_best_val
            best_x, best_y = batch_best_x, batch_best_y
            no_improve = 0            # reset on improvement
        else:
            no_improve += batch_size

        # early‑stop after many draws without improvement
        if no_improve >= patience:   # dynamic patience
            break

    # ----------- cheap local refinement -----------
    # Take a handful of Gaussian steps around the current best point.
    # The step scale shrinks gradually so we start broad and finish fine‑grained.
    step_scales = np.linspace(0.5, 0.1, 30)   # larger steps first, smaller later
    for scale in step_scales:
        step = np.random.normal(scale=scale, size=2)
        cand_x = np.clip(best_x + step[0], *bounds)
        cand_y = np.clip(best_y + step[1], *bounds)
        cand_val = evaluate_function(cand_x, cand_y)
        if cand_val < best_value:
            best_x, best_y, best_value = cand_x, cand_y, cand_val

    return best_x, best_y, best_value


# EVOLVE-BLOCK-END


# This part remains fixed (not evolved)
def evaluate_function(x, y):
    """The complex function we're trying to minimize.
    Supports both scalar and NumPy array inputs for vectorised evaluation."""
    # NumPy automatically broadcasts over arrays, so the same expression works
    # for single (float) values and for batches of values.
    return np.sin(x) * np.cos(y) + np.sin(x * y) + (x**2 + y**2) / 20


def run_search():
    x, y, value = search_algorithm()
    return x, y, value


if __name__ == "__main__":
    x, y, value = run_search()
    print(f"Found minimum at ({x}, {y}) with value {value}")
