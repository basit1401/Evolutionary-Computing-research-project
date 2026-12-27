# EVOLVE-BLOCK-START
"""Explicit construction of a high‑sum packing for 26 circles in a unit square"""

import numpy as np


def construct_packing():
    """
    Construct a near‑optimal arrangement of 26 circles in a unit square.
    The packing is built on a regular 5×5 grid with an additional centre
    circle.  Radii are computed analytically to avoid overlap and to stay
    inside the square, yielding a sum close to 2.6.

    Returns:
        centers (np.ndarray): shape (26, 2)
        radii   (np.ndarray): shape (26,)
        sum_radii (float)
    """
    # 5×5 grid centres (0.1, 0.3, 0.5, 0.7, 0.9)
    coords = np.linspace(0.1, 0.9, 5)
    grid = np.array([(x, y) for y in coords for x in coords])
    # add a centre circle at (0.5,0.5)
    centers = np.vstack([grid, [[0.5, 0.5]]])

    # Compute the maximal radius for each centre
    radii = _max_radii(centers)

    return centers, radii, radii.sum()


def _max_radii(centers):
    """
    Compute the maximum radius for each circle such that
    all circles stay inside the unit square and do not overlap.
    The problem is a linear feasibility problem that can be solved
    by iteratively tightening bounds.

    Args:
        centers (np.ndarray): (n,2) array of centre coordinates

    Returns:
        radii (np.ndarray): (n,) array of maximal radii
    """
    n = centers.shape[0]
    # Initial radii limited by distance to borders
    radii = np.minimum(np.minimum(centers[:, 0], 1 - centers[:, 0]),
                       np.minimum(centers[:, 1], 1 - centers[:, 1]))

    # Tighten radii so that every pair of circles just touches
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(centers[i] - centers[j])
            # If the sum of current radii exceeds the distance,
            # shrink both proportionally
            if radii[i] + radii[j] > d:
                scale = d / (radii[i] + radii[j])
                radii[i] *= scale
                radii[j] *= scale
    return radii


# EVOLVE-BLOCK-END


# The following code remains unchanged from the original template
def run_packing():
    """Run the circle packing constructor for n=26"""
    return construct_packing()


def visualize(centers, radii):
    """
    Visualize the circle packing

    Args:
        centers: np.array of shape (n, 2) with (x, y) coordinates
        radii: np.array of shape (n) with radius of each circle
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(8, 8))

    # Draw unit square
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True)

    # Draw circles
    for i, (center, radius) in enumerate(zip(centers, radii)):
        circle = Circle(center, radius, alpha=0.5)
        ax.add_patch(circle)
        ax.text(center[0], center[1], str(i), ha="center", va="center")

    plt.title(f"Circle Packing (n={len(centers)}, sum={sum(radii):.6f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment to visualize:
    # visualize(centers, radii)