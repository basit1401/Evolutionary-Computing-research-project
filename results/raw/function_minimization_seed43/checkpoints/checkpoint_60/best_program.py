# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1500, bounds=(-5, 5)):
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

    # ----------- random exploration phase (vectorised) -----------
    # Use batches to evaluate many points at once – this is faster and gives a
    # better chance of spotting a good region early.
    batch_size = 20                                 # size of each random batch
    patience = max(200, iterations // 5)            # dynamic early‑stop tolerance
    no_improve = 0                                  # counts consecutive non‑improving batches

    for start in range(0, iterations, batch_size):
        # Determine actual size of the last batch (may be smaller)
        cur_batch = min(batch_size, iterations - start)

        # Draw a batch of random points
        xs = np.random.uniform(bounds[0], bounds[1], size=cur_batch)
        ys = np.random.uniform(bounds[0], bounds[1], size=cur_batch)

        # Vectorised evaluation
        vals = evaluate_function(xs, ys)

        # Best point from this batch
        batch_min_idx = np.argmin(vals)
        batch_best_val = vals[batch_min_idx]
        batch_best_x = xs[batch_min_idx]
        batch_best_y = ys[batch_min_idx]

        if batch_best_val < best_value:
            best_value = batch_best_val
            best_x, best_y = batch_best_x, batch_best_y
            no_improve = 0          # reset on improvement
        else:
            no_improve += cur_batch

        # Early‑stop when we have gone ‘patience’ draws without improvement
        if no_improve >= patience:
            break

    # ----------- cheap local refinement -----------
    # Perform a series of Gaussian perturbations whose step size shrinks
    # from relatively large to very small – this mimics a simple simulated‑annealing schedule.
    step_scales = np.linspace(0.5, 0.05, 30)   # 30 steps, large → tiny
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
    """The complex function we're trying to minimize"""
    return np.sin(x) * np.cos(y) + np.sin(x * y) + (x**2 + y**2) / 20


def run_search():
    x, y, value = search_algorithm()
    return x, y, value


if __name__ == "__main__":
    x, y, value = run_search()
    print(f"Found minimum at ({x}, {y}) with value {value}")
