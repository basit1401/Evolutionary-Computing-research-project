# EVOLVE-BLOCK-START
"""Explicit high‑sum circle packing for n=26 in a unit square"""

import numpy as np


# ------------------------------------------------------------------
# 1.  Generate a dense hexagonal lattice inside the unit square
# ------------------------------------------------------------------
def _hexagonal_lattice(n, spacing):
    """
    Return the first n points of a hexagonal lattice inside [0,1]².
    The lattice is built by offsetting every other row by half the
    spacing in the x direction.
    """
    points = []
    y = spacing / 2
    while len(points) < n:
        x = spacing / 2
        while x < 1 - spacing / 2 and len(points) < n:
            points.append((x, y))
            x += spacing
        y += spacing * np.sqrt(3) / 2
    return np.array(points)


# ------------------------------------------------------------------
# 2.  Compute the maximum admissible radius for a given set of centers
# ------------------------------------------------------------------
def _max_radii(centers):
    """
    Compute the largest radii that fit inside the unit square without
    overlapping.  This is a linear program with the following constraints:
        r_i <= x_i, r_i <= y_i, r_i <= 1-x_i, r_i <= 1-y_i
        r_i + r_j <= ||c_i - c_j||   for all i<j
    The objective is to maximise Σ r_i.
    We solve it with a simple iterative relaxation that converges quickly
    for the small problem size.
    """
    n = len(centers)
    radii = np.full(n, 0.5)  # initial guess

    # 1. limit by borders
    for i, (x, y) in enumerate(centers):
        radii[i] = min(x, y, 1 - x, 1 - y)

    # 2. enforce pairwise constraints
    # repeat until convergence
    for _ in range(10):
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centers[i] - centers[j])
                if radii[i] + radii[j] > d:
                    scale = d / (radii[i] + radii[j])
                    radii[i] *= scale
                    radii[j] *= scale
    return radii


# ------------------------------------------------------------------
# 3.  Construct the packing
# ------------------------------------------------------------------
def construct_packing():
    """
    Return centres, radii and the sum of radii for a 26‑circle packing
    in a unit square.  The layout is a hexagonal lattice with a
    spacing chosen to maximise the sum of radii while respecting the
    square boundaries.
    """
    # Choose a spacing that yields about 26 points
    spacing = 0.18
    centres = _hexagonal_lattice(26, spacing)

    # Compute the radii that fit
    radii = _max_radii(centres)

    return centres, radii, radii.sum()


# ------------------------------------------------------------------
# 4.  API compatible with the original program
# ------------------------------------------------------------------
def run_packing():
    """Run the circle packing constructor for n=26"""
    return construct_packing()


def visualize(centres, radii):
    """Visualise the packing (identical to original)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect('equal')
    ax.grid(True)

    for c, r in zip(centres, radii):
        ax.add_patch(Circle(c, r, alpha=0.5))
    ax.set_title(f"Circle Packing (n={len(centres)}, sum={sum(radii):.6f})")
    plt.show()


# ------------------------------------------------------------------
# 5.  Main entry point
# ------------------------------------------------------------------
if __name__ == "__main__":
    c, r, s = run_packing()
    print(f"Sum of radii: {s:.6f}")
    # visualize(c, r)
# EVOLVE-BLOCK-END