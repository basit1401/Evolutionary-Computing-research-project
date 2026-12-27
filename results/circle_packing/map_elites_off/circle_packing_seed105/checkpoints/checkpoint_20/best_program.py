# EVOLVE-BLOCK-START
"""
Constructor-based circle packing for n=26 circles

The goal is to place 26 circles in a unit square such that the sum of the radii is
maximized while maintaining non‑overlap and containment constraints.
This implementation uses a deterministic layout inspired by a hexagonal lattice
and a simple but effective pairwise radius relaxation scheme.
"""

import numpy as np

# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def _dist(a, b):
    """Euclidean distance between two 2‑D points."""
    return np.hypot(a[0] - b[0], a[1] - b[1])


def _border_dist(pt):
    """Shortest distance from a point to the four square borders."""
    x, y = pt
    return min(x, y, 1 - x, 1 - y)


# --------------------------------------------------------------------------- #
# Packing construction
# --------------------------------------------------------------------------- #
def construct_packing():
    """
    Return a pre‑defined packing of 26 circles in a unit square.

    Returns
    -------
    centers : np.ndarray, shape (26, 2)
        (x, y) coordinates of each circle centre.
    radii : np.ndarray, shape (26,)
        Radius of each circle.
    sum_radii : float
        Sum of all radii.
    """
    n = 26
    centers = np.zeros((n, 2))

    # --- 1. Central circle -------------------------------------------------
    centers[0] = [0.5, 0.5]

    # --- 2. First ring (8 circles) -----------------------------------------
    r1 = 0.28  # radius of the first ring from the centre
    for i in range(8):
        theta = 2 * np.pi * i / 8
        centers[i + 1] = [0.5 + r1 * np.cos(theta), 0.5 + r1 * np.sin(theta)]

    # --- 3. Second ring (16 circles) --------------------------------------
    r2 = 0.56  # radius of the second ring from the centre
    for i in range(16):
        theta = 2 * np.pi * i / 16
        centers[i + 9] = [0.5 + r2 * np.cos(theta), 0.5 + r2 * np.sin(theta)]

    # Ensure all centres lie inside the unit square
    centers = np.clip(centers, 0.0, 1.0)

    # --- 4. Compute radii --------------------------------------------------
    radii = _compute_radii(centers)

    return centers, radii, radii.sum()


def _compute_radii(centers, max_iter=10, eps=1e-6):
    """
    Compute the largest possible radii for a given set of centres.

    The algorithm starts with the maximum radius allowed by the borders
    and iteratively relaxes pairwise constraints until convergence.

    Parameters
    ----------
    centers : np.ndarray, shape (n, 2)
    max_iter : int
        Maximum number of relaxation iterations.
    eps : float
        Convergence tolerance.

    Returns
    -------
    radii : np.ndarray, shape (n,)
    """
    n = centers.shape[0]
    # Initial radii limited by distance to the borders
    radii = np.array([_border_dist(pt) for pt in centers])

    # Pairwise relaxation
    for _ in range(max_iter):
        max_delta = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                d = _dist(centers[i], centers[j])
                if radii[i] + radii[j] > d:
                    # Reduce radii proportionally
                    scale = d / (radii[i] + radii[j])
                    new_i, new_j = radii[i] * scale, radii[j] * scale
                    max_delta = max(max_delta, abs(radii[i] - new_i), abs(radii[j] - new_j))
                    radii[i], radii[j] = new_i, new_j
        if max_delta < eps:
            break
    return radii


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def run_packing():
    """Run the circle packing constructor for n=26."""
    return construct_packing()


def visualize(centers, radii):
    """
    Visualise the packing using matplotlib.

    Parameters
    ----------
    centers : np.ndarray, shape (n, 2)
    radii : np.ndarray, shape (n,)
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True)

    for i, (c, r) in enumerate(zip(centers, radii)):
        circle = Circle(c, r, alpha=0.5, edgecolor="black")
        ax.add_patch(circle)
        ax.text(c[0], c[1], str(i), ha="center", va="center")

    plt.title(f"Circle Packing (n={len(centers)}, sum={radii.sum():.6f})")
    plt.show()


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment the next line to see the layout
    # visualize(centers, radii)
# EVOLVE-BLOCK-END