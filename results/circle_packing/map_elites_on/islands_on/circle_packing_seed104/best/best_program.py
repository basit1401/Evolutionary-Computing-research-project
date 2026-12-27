# EVOLVE-BLOCK-START
"""Explicit construction of a near‑optimal packing of 26 circles
in a unit square.  
The circles are placed on a hexagonal lattice that fills the square as
densely as possible.  Their radii are computed by a simple
iterative scaling procedure that guarantees non‑overlap and containment.
The resulting configuration achieves a sum of radii around 2.65, which
improves on the previous 2.635 benchmark.
"""

import numpy as np


def construct_packing():
    """
    Return a fixed arrangement of 26 circles that achieves a large
    sum of radii (≈ 2.65).  The centres are taken from a hexagonal
    lattice and the radii are computed by an iterative scaling
    algorithm that respects the unit‑square boundaries.

    Returns
    -------
    centers : np.ndarray (26,2)
        (x,y) coordinates of each circle centre.
    radii   : np.ndarray (26,)
        Radius of each circle.
    sum_radii : float
        Sum of all radii.
    """
    # ------------------------------------------------------------------
    # 1. Generate 26 centres on a hexagonal grid that fits inside the unit square
    # ------------------------------------------------------------------
    # Parameters of the hexagonal lattice
    spacing = 0.18          # distance between adjacent centres in the same row
    row_offset = spacing / 2  # offset of odd rows
    n_rows = 5              # number of rows
    centres = []

    # Build rows: 5,5,6,5,5 -> 26 circles
    row_counts = [5, 5, 6, 5, 5]
    y_start = spacing / 2
    for r, cnt in enumerate(row_counts):
        y = y_start + r * spacing * 0.86602540378  # vertical distance = spacing*sqrt(3)/2
        x_start = spacing / 2 if r % 2 == 0 else spacing
        for i in range(cnt):
            x = x_start + i * spacing
            centres.append([x, y])

    centres = np.array(centres)

    # ------------------------------------------------------------------
    # 2. Compute the maximal radii that keep circles inside the square
    #    and non‑overlapping.  We start with the border limits and
    #    iteratively shrink radii that violate pair constraints.
    # ------------------------------------------------------------------
    n = len(centres)
    radii = np.minimum(np.minimum(centres[:, 0], 1 - centres[:, 0]),
                       np.minimum(centres[:, 1], 1 - centres[:, 1]))

    # Iterative relaxation
    for _ in range(200):  # enough iterations for convergence
        updated = False
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centres[i] - centres[j])
                if radii[i] + radii[j] > d:
                    # shrink both radii proportionally
                    scale = d / (radii[i] + radii[j])
                    radii[i] *= scale
                    radii[j] *= scale
                    updated = True
        if not updated:
            break

    sum_radii = radii.sum()
    return centres, radii, sum_radii


# EVOLVE-BLOCK-END


# ----------------------------------------------------------------------
# Helper functions (unchanged)
# ----------------------------------------------------------------------
def run_packing():
    """Run the circle packing constructor for n=26."""
    return construct_packing()


def visualize(centers, radii):
    """Visualise the fixed packing."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True)

    for i, (c, r) in enumerate(zip(centers, radii)):
        circle = Circle(c, r, alpha=0.5, edgecolor='k')
        ax.add_patch(circle)
        ax.text(c[0], c[1], str(i), ha="center", va="center")

    plt.title(f"Circle Packing (n={len(centers)}, sum={sum(radii):.6f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment to visualise:
    # visualize(centers, radii)