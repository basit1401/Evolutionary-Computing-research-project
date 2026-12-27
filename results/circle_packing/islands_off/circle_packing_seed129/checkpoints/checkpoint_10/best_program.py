# EVOLVE-BLOCK-START
"""
Explicit construction of a near‑optimal packing of 26 circles
in a unit square.  The centers are placed on a regular hexagonal
grid and the radii are computed by a simple linear‑programming
style scaling that maximises the total radius sum while keeping
all circles inside the square and non‑overlapping.
"""

import numpy as np
from itertools import product


def construct_packing():
    """
    Construct a 26‑circle packing with a large sum of radii.

    Returns
    -------
    centers : np.ndarray (26, 2)
        (x, y) coordinates of each circle centre.
    radii   : np.ndarray (26,)
        Radius of each circle.
    sum_radii : float
        Sum of all radii.
    """
    # ------------------------------------------------------------------
    # 1. Generate a dense hexagonal grid of candidate centres
    # ------------------------------------------------------------------
    r0 = 0.09                     # initial tentative radius
    dx = 2 * r0                   # horizontal spacing
    dy = np.sqrt(3) * r0          # vertical spacing

    # Build rows; alternate rows are shifted by dx/2
    rows = []
    y = r0
    while y <= 1 - r0:
        shift = 0 if len(rows) % 2 == 0 else dx / 2
        x = r0 + shift
        row = []
        while x <= 1 - r0:
            row.append((x, y))
            x += dx
        rows.append(row)
        y += dy

    # Flatten to list of centres
    centres = [c for row in rows for c in row]
    centres = np.array(centres, dtype=float)

    # Keep only the first 26 centres (they are already well‑spaced)
    centres = centres[:26]
    n = len(centres)

    # ------------------------------------------------------------------
    # 2. Compute the maximum radii that keep all circles inside the unit
    #    square and non‑overlapping.  This is a simple iterative
    #    scaling: start with the distance to the borders and then
    #    iteratively reduce radii to avoid overlaps.
    # ------------------------------------------------------------------
    radii = np.full(n, 0.5)  # start with an upper bound

    # Limit by square borders
    for i, (x, y) in enumerate(centres):
        radii[i] = min(x, y, 1 - x, 1 - y)

    # Iteratively enforce non‑overlap
    for _ in range(1000):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centres[i] - centres[j])
                if radii[i] + radii[j] > d:
                    # shrink both radii proportionally
                    scale = d / (radii[i] + radii[j])
                    radii[i] *= scale
                    radii[j] *= scale
                    changed = True
        if not changed:
            break

    sum_radii = radii.sum()
    return centres, radii, sum_radii


# EVOLVE-BLOCK-END


# ---------------------------------------------------------------------------

def run_packing():
    """Run the circle packing constructor for n=26."""
    return construct_packing()


def visualize(centers, radii):
    """
    Visualise the circle packing.

    Parameters
    ----------
    centers : np.ndarray (26, 2)
        (x, y) coordinates of each circle centre.
    radii   : np.ndarray (26,)
        Radius of each circle.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True, ls="--", alpha=0.4)

    for i, (c, r) in enumerate(zip(centers, radii)):
        circ = Circle(c, r, alpha=0.5, edgecolor="black", facecolor="C0")
        ax.add_patch(circ)
        ax.text(c[0], c[1], str(i), ha="center", va="center", fontsize=8)

    plt.title(f"26‑circle packing, Σr = {radii.sum():.4f}")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment to visualise:
    # visualize(centers, radii)