# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles"""

import numpy as np
from math import sqrt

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
    dy = sqrt(3) / 6          # vertical spacing between rows
    dx = 1 / 6                # horizontal spacing between adjacent circles

    # Build rows: 6,5,6,5,4 = 26 circles
    rows = [6, 5, 6, 5, 4]
    centers = []

    # Starting y so that the whole pattern fits inside [0,1]
    y_start = dy
    for r_idx, num in enumerate(rows):
        y = y_start + r_idx * dy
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
    This routine iteratively shrinks radii to avoid overlaps and then
    attempts a small relaxation to increase the radii if possible.
    """
    n = len(centers)

    # Initial radii limited by distance to borders
    radii = np.minimum(np.minimum(centers[:, 0], 1 - centers[:, 0]),
                       np.minimum(centers[:, 1], 1 - centers[:, 1]))

    # Iteratively shrink radii to avoid overlaps
    changed = True
    while changed:
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centers[i] - centers[j])
                if radii[i] + radii[j] > d:
                    # Scale both radii proportionally
                    scale = d / (radii[i] + radii[j])
                    new_i, new_j = radii[i] * scale, radii[j] * scale
                    if new_i < radii[i] - 1e-12 or new_j < radii[j] - 1e-12:
                        radii[i], radii[j] = new_i, new_j
                        changed = True

    # Small relaxation: try to increase each radius slightly if space allows
    eps = 1e-4
    for i in range(n):
        # Max possible increase limited by borders
        max_inc = min(centers[i, 0] - radii[i],
                      1 - centers[i, 0] - radii[i],
                      centers[i, 1] - radii[i],
                      1 - centers[i, 1] - radii[i])
        if max_inc <= 0:
            continue
        # Check neighbors
        for j in range(n):
            if i == j:
                continue
            d = np.linalg.norm(centers[i] - centers[j])
            if radii[i] + eps + radii[j] > d:
                max_inc = min(max_inc, d - radii[j] - radii[i])
        radii[i] += min(eps, max_inc)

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