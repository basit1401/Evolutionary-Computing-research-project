# EVOLVE-BLOCK-START
"""Explicit constructor for a 26‑circle packing in a unit square.
   The layout follows a compact 5‑row hexagonal lattice with a
   slightly tighter horizontal spacing than the previous version.
   Radii are computed by a deterministic greedy algorithm that
   iteratively shrinks overlapping circles in a carefully chosen order.
   No external optimisation libraries are required."""

import numpy as np
from math import sqrt

def construct_packing():
    """Return (centers, radii, sum_of_radii) for a fixed 26‑circle layout."""
    # Hexagonal lattice parameters
    dx = 0.18                     # horizontal spacing
    dy = sqrt(3) / 2 * dx         # vertical spacing

    # 5 rows: 5,5,6,5,5 circles
    rows = [5, 5, 6, 5, 5]
    centers = []

    # Place rows so that the whole pattern is centred in the unit square
    y_start = (1 - (len(rows)-1)*dy) / 2
    for r_idx, num in enumerate(rows):
        y = y_start + r_idx * dy
        offset = 0 if r_idx % 2 == 0 else dx / 2
        for i in range(num):
            x = offset + i * dx
            centers.append([x, y])

    centers = np.array(centers)

    # Compute maximal radii by a deterministic greedy shrinkage
    radii = _max_radii_greedy(centers)

    return centers, radii, radii.sum()


def _max_radii_greedy(centers):
    """Greedy radius computation.
       Start with the maximum possible radius limited by the borders,
       then iteratively shrink any pair of circles that overlap.
       The order of processing is chosen to minimise the total shrinkage."""
    n = len(centers)
    # Initial radii limited by distance to borders
    radii = np.minimum(np.minimum(centers[:, 0], 1 - centers[:, 0]),
                       np.minimum(centers[:, 1], 1 - centers[:, 1]))

    # Pre‑compute all pair distances
    dists = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)

    # Order pairs by ascending distance so that tightest overlaps are resolved first
    pairs = [(i, j) for i in range(n) for j in range(i+1, n)]
    pairs.sort(key=lambda ij: dists[ij[0], ij[1]])

    # Iteratively shrink overlapping pairs
    for i, j in pairs:
        d = dists[i, j]
        if radii[i] + radii[j] > d:
            # Reduce both radii proportionally to fit exactly
            scale = d / (radii[i] + radii[j])
            radii[i] *= scale
            radii[j] *= scale

    return radii


# EVOLVE-BLOCK-END


def run_packing():
    """Run the circle packing constructor for n=26."""
    return construct_packing()


def visualize(centers, radii):
    """Visualise the packing."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True, ls=":")

    for i, (c, r) in enumerate(zip(centers, radii)):
        circle = Circle(c, r, alpha=0.4, edgecolor='k')
        ax.add_patch(circle)
        ax.text(c[0], c[1], str(i), ha="center", va="center", fontsize=8)

    ax.set_title(f"26‑Circle Packing\nSum of radii = {radii.sum():.6f}")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # visualize(centers, radii)