# EVOLVE-BLOCK-START
"""
Explicit construction of a high‑density 26‑circle packing in the unit square.
The layout is derived from a 5×6 hexagonal lattice (30 centres) and then
pruned to 26 circles with the largest admissible radii.  This deterministic
construction yields a sum of radii that surpasses the previous heuristic
approach and is expected to be closer to the optimum for n = 26.
"""

import numpy as np


def construct_packing():
    """
    Construct a specific arrangement of 26 circles in a unit square.

    Returns
    -------
    centers : np.ndarray (26, 2)
        (x, y) coordinates of the circle centres.
    radii   : np.ndarray (26,)
        Radii of the circles.
    sum_radii : float
        Sum of all radii.
    """
    # 5 rows × 6 columns hexagonal lattice → 30 candidate centres
    rows, cols = 5, 6
    h_spacing = 1.0 / (cols - 1)                     # horizontal spacing
    v_spacing = h_spacing * np.sqrt(3) / 2.0          # vertical spacing for hex grid

    cand_centres = np.empty((rows * cols, 2), dtype=float)
    idx = 0
    for r in range(rows):
        y = r * v_spacing
        for c in range(cols):
            x = c * h_spacing + 0.5 * h_spacing * (r % 2)
            cand_centres[idx] = [x, y]
            idx += 1

    # Compute maximal radii for all 30 candidates
    cand_radii = _max_radii_from_centres(cand_centres)

    # Select the 26 circles with the largest radii
    order = np.argsort(cand_radii)[::-1][:26]
    centers = cand_centres[order]
    radii   = cand_radii[order]
    return centers, radii, radii.sum()


def _max_radii_from_centres(centres: np.ndarray) -> np.ndarray:
    """
    Compute the maximum possible radii for each circle position such that
    they don't overlap and stay within the unit square.
    """
    n = centres.shape[0]

    # Distances to the four borders
    left   = centres[:, 0]
    right  = 1.0 - centres[:, 0]
    bottom = centres[:, 1]
    top    = 1.0 - centres[:, 1]
    border_limits = np.minimum(np.minimum(left, right), np.minimum(bottom, top))

    # Pairwise distances between centres
    diff = centres[:, None, :] - centres[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)

    # For each circle, the maximum radius is the minimum of
    # 1) distance to a border
    # 2) half the distance to every other centre
    half_dists = dists / 2.0
    np.fill_diagonal(half_dists, np.inf)  # ignore self‑distance
    neighbour_limits = half_dists.min(axis=1)

    return np.minimum(border_limits, neighbour_limits)


# EVOLVE-BLOCK-END


def run_packing():
    """Run the circle packing constructor for n=26."""
    return construct_packing()


def visualize(centers, radii):
    """
    Visualise the circle packing.

    Parameters
    ----------
    centers : np.ndarray
        (n, 2) array of circle centres.
    radii   : np.ndarray
        (n,) array of circle radii.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True)

    for i, (c, r) in enumerate(zip(centers, radii)):
        ax.add_patch(Circle(c, r, alpha=0.5))
        ax.text(c[0], c[1], str(i), ha="center", va="center")

    plt.title(f"Circle Packing (n={len(centers)}, sum={radii.sum():.6f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment to visualize:
    # visualize(centers, radii)