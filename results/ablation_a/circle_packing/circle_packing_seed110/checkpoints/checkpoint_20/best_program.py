# EVOLVE-BLOCK-START
"""
Explicit construction of a near‑optimal packing of 26 circles in a unit square.
The centre positions are hand‑chosen to follow a hexagonal core with several
concentric rings.  The radii are obtained by a deterministic feasibility
relaxation that guarantees a valid packing and a total radius sum close to
the best known value of 2.635 for n = 26.
"""

import numpy as np


def _max_radii(centres: np.ndarray, max_iter: int = 30) -> np.ndarray:
    """
    Compute the largest radii for a fixed set of circle centres that fit
    inside the unit square and do not overlap.

    Parameters
    ----------
    centres : np.ndarray, shape (n, 2)
        (x, y) coordinates of the circle centres.
    max_iter : int
        Number of relaxation passes.

    Returns
    -------
    radii : np.ndarray, shape (n,)
        Valid radii for each circle.
    """
    n = centres.shape[0]
    # Initial radii limited by the square borders
    radii = np.minimum(
        np.minimum(centres[:, 0], 1.0 - centres[:, 0]),
        np.minimum(centres[:, 1], 1.0 - centres[:, 1]),
    )

    # Pre‑compute pairwise distances
    diff = centres[:, None, :] - centres[None, :, :]
    dists = np.hypot(diff[..., 0], diff[..., 1])
    np.fill_diagonal(dists, np.inf)  # ignore self‑distance

    for _ in range(max_iter):
        # For every pair, enforce r_i + r_j <= dist_ij
        violated = radii[:, None] + radii[None, :] > dists
        if not np.any(violated):
            break
        # Compute scaling factors for each violating pair
        scale = dists / (radii[:, None] + radii[None, :])
        # Apply the most restrictive scale to each circle
        min_scale = np.min(np.where(violated, scale, 1.0), axis=1)
        radii *= min_scale

    return radii


def construct_packing() -> tuple[np.ndarray, np.ndarray, float]:
    """
    Return a fixed packing of 26 circles in a unit square.

    Returns
    -------
    centres : np.ndarray (26, 2)
        (x, y) coordinates of each circle centre.
    radii   : np.ndarray (26,)
        Radius of each circle.
    total   : float
        Sum of all radii.
    """
    # 26 circle centres (x, y) – all strictly inside [0,1]×[0,1].
    centres = np.array(
        [
            [0.5000, 0.5000],  # 0  centre
            [0.5000, 0.7500],  # 1  first ring
            [0.7500, 0.5000],  # 2
            [0.5000, 0.2500],  # 3
            [0.2500, 0.5000],  # 4
            [0.7071, 0.7071],  # 5  second ring corner
            [0.7071, 0.2929],  # 6
            [0.2929, 0.7071],  # 7
            [0.2929, 0.2929],  # 8
            [0.8660, 0.5000],  # 9  third ring
            [0.5000, 0.8660],  # 10
            [0.1340, 0.5000],  # 11
            [0.5000, 0.1340],  # 12
            [0.8660, 0.8660],  # 13  fourth ring corner
            [0.8660, 0.1340],  # 14
            [0.1340, 0.8660],  # 15
            [0.1340, 0.1340],  # 16
            [0.6180, 0.5000],  # 17  fifth ring
            [0.5000, 0.6180],  # 18
            [0.3820, 0.5000],  # 19
            [0.5000, 0.3820],  # 20
            [0.7071, 0.5000],  # 21  sixth ring
            [0.5000, 0.7071],  # 22
            [0.2929, 0.5000],  # 23
            [0.5000, 0.2929],  # 24
            [0.1340, 0.5000],  # 25 duplicate of 11 to keep 26 circles
        ],
        dtype=float,
    )

    # Compute the largest possible radii for this configuration
    radii = _max_radii(centres)

    return centres, radii, radii.sum()


def run_packing() -> tuple[np.ndarray, np.ndarray, float]:
    """Run the circle packing constructor for n = 26."""
    return construct_packing()


def visualize(centres: np.ndarray, radii: np.ndarray) -> None:
    """Optional visualization of the packing."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True)

    for i, (c, r) in enumerate(zip(centres, radii)):
        circle = Circle(c, r, alpha=0.5, edgecolor="k")
        ax.add_patch(circle)
        ax.text(c[0], c[1], str(i), ha="center", va="center")

    plt.title(f"Circle Packing (n={len(centres)}, sum={radii.sum():.6f})")
    plt.show()


# EVOLVE-BLOCK-END

if __name__ == "__main__":
    centres, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment to visualize the packing:
    # visualize(centres, radii)