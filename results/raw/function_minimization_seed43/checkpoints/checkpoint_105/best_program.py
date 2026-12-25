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

    # ----------- random exploration phase (vectorised batches) -----------
    batch_size = 20                                 # points per NumPy call
    patience = max(200, iterations // 5)            # early‑stop tolerance
    no_improve = 0

    for start in range(0, iterations, batch_size):
        cur_batch = min(batch_size, iterations - start)

        # draw a whole batch at once
        xs = np.random.uniform(bounds[0], bounds[1], size=cur_batch)
        ys = np.random.uniform(bounds[0], bounds[1], size=cur_batch)

        # evaluate the batch in one call (supports both scalars and arrays)
        vals = evaluate_function(xs, ys)

        # best point from this batch
        batch_min_idx = np.argmin(vals)
        batch_best_val = vals[batch_min_idx]
        batch_best_x = xs[batch_min_idx]
        batch_best_y = ys[batch_min_idx]

        if batch_best_val < best_value:
            best_value = batch_best_val
            best_x, best_y = batch_best_x, batch_best_y
            no_improve = 0
        else:
            no_improve += cur_batch

        if no_improve >= patience:
            break

    # ----------- cheap local refinement (geometric annealing) -----------
    # Start with relatively large perturbations and shrink them smoothly.
    step_scales = np.geomspace(0.5, 0.02, 60)   # 60 steps, large → very tiny
    for scale in step_scales:
        step = np.random.normal(scale=scale, size=2)
        cand_x = np.clip(best_x + step[0], *bounds)
        cand_y = np.clip(best_y + step[1], *bounds)
        cand_val = evaluate_function(cand_x, cand_y)
        if cand_val < best_value:
            best_x, best_y, best_value = cand_x, cand_y, cand_val

    # ----- deterministic tiny hill‑climb (5 passes) -----
    tiny_step = 0.01
    for _ in range(5):
        improved = False
        for dx, dy in [(tiny_step, 0), (-tiny_step, 0),
                       (0, tiny_step), (0, -tiny_step)]:
            cand_x = np.clip(best_x + dx, *bounds)
            cand_y = np.clip(best_y + dy, *bounds)
            cand_val = evaluate_function(cand_x, cand_y)
            if cand_val < best_value:
                best_x, best_y, best_value = cand_x, cand_y, cand_val
                improved = True
        if not improved:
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
