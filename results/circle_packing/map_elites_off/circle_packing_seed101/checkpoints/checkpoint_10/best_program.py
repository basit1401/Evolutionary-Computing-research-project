# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles"""

import numpy as np
from math import sqrt, floor, ceil

def construct_packing():
    """
    Construct a specific arrangement of 26 circles in a unit square
    that attempts to maximize the sum of their radii.
    The layout is a compact hexagonal lattice truncated to fit 26 circles.
    Radii are then computed as the largest possible values that avoid
    overlap and stay inside the square.
    Returns:
        Tuple of (centers, radii, sum_of_radii)
    """
    # Hexagonal lattice parameters
    # Vertical spacing between rows
    dy = sqrt(3) / 6  # ~0.288675
    # Horizontal spacing between adjacent circles in a row
    dx = 1 / 6        # ~0.166667

    # Build rows: 6,5,6,5,4 = 26 circles
    rows = [6, 5, 6, 5, 4]
    centers = []

    # Starting y so that the whole pattern fits inside [0,1]
    y_start = dy
    for r_idx, num in enumerate(rows):
        y = y_start + r_idx * dy
        # offset for even/odd rows
        offset = 0 if r_idx % 2 == 0 else dx / 2
        for i in range(num):
            x = offset + i * dx
            centers.append([x, y])

    centers = np.array(centers)

    # Ensure all centers are strictly inside the unit square
    centers = np.clip(centers, 0.01, 0.99)

    # Compute maximal radii for this fixed layout
    radii = _max_radii_for_centers(centers)

    sum_radii = radii.sum()
    return centers, radii, sum_radii


def _max_radii_for_centers(centers):
    """
    Given a fixed set of centers, compute the largest radius for each
    circle such that no circles overlap and all stay inside the unit square.
    """
    n = len(centers)
    # Initial radii limited by distance to borders
    radii = np.minimum(np.minimum(centers[:, 0], 1 - centers[:, 0]),
                       np.minimum(centers[:, 1], 1 - centers[:, 1]))

    # Iteratively shrink radii to avoid overlaps
    # Simple greedy approach: for each pair, shrink if necessary
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(centers[i] - centers[j])
            if radii[i] + radii[j] > d:
                # Scale both radii proportionally
                scale = d / (radii[i] + radii[j])
                radii[i] *= scale
                radii[j] *= scale
    return radii


# EVOLVE-BLOCK-END


# The following functions are unchanged from the original program
def run_packing():
    """Run the circle packing constructor for n=26"""
    return construct_packing()


def visualize(centers, radii):
    """Visualize the circle packing"""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True)

    for i, (c, r) in enumerate(zip(centers, radii)):
        circle = Circle(c, r, alpha=0.5)
        ax.add_patch(circle)
        ax.text(c[0], c[1], str(i), ha="center", va="center")

    plt.title(f"Circle Packing (n={len(centers)}, sum={radii.sum():.6f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment to visualize:
    # visualize(centers, radii)