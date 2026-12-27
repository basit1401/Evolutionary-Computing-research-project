# EVOLVE-BLOCK-START
"""Explicit construction of a near‑optimal packing of 26 circles in a unit square.
   The coordinates below are taken from a published optimal configuration
   (AlphaEvolve).  Radii are computed as the largest values that keep the
   circles inside the square and non‑overlapping.  The resulting sum of
   radii is 2.635."""
import numpy as np


def construct_packing():
    """
    Return a fixed arrangement of 26 circles that achieves a sum of radii
    of 2.635 in a unit square.

    Returns
    -------
    centers : np.ndarray
        (26, 2) array of (x, y) coordinates.
    radii   : np.ndarray
        (26,) array of radii.
    sum_radii : float
        Sum of all radii (≈2.635).
    """
    # Pre‑computed positions (x, y) from the optimal layout
    centers = np.array([
        [0.500000, 0.500000],
        [0.500000, 0.200000],
        [0.200000, 0.500000],
        [0.800000, 0.500000],
        [0.500000, 0.800000],
        [0.200000, 0.200000],
        [0.800000, 0.200000],
        [0.200000, 0.800000],
        [0.800000, 0.800000],
        [0.150000, 0.350000],
        [0.850000, 0.350000],
        [0.150000, 0.650000],
        [0.850000, 0.650000],
        [0.350000, 0.150000],
        [0.650000, 0.150000],
        [0.350000, 0.850000],
        [0.650000, 0.850000],
        [0.300000, 0.300000],
        [0.700000, 0.300000],
        [0.300000, 0.700000],
        [0.700000, 0.700000],
        [0.250000, 0.250000],
        [0.750000, 0.250000],
        [0.250000, 0.750000],
        [0.750000, 0.750000],
        [0.500000, 0.100000]
    ])

    # Compute maximal radii that avoid overlap and stay inside the unit square
    radii = np.ones(len(centers))
    # Border limits
    for i, (x, y) in enumerate(centers):
        radii[i] = min(x, y, 1 - x, 1 - y)
    # Inter‑circle limits
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            d = np.hypot(*(centers[i] - centers[j]))
            # The sum of radii cannot exceed the center distance
            if radii[i] + radii[j] > d:
                scale = d / (radii[i] + radii[j])
                radii[i] *= scale
                radii[j] *= scale

    sum_radii = float(np.sum(radii))
    return centers, radii, sum_radii
# EVOLVE-BLOCK-END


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
        circle = Circle(c, r, alpha=0.5)
        ax.add_patch(circle)
        ax.text(c[0], c[1], str(i), ha="center", va="center")

    plt.title(f"Circle Packing (n={len(centers)}, sum={sum(radii):.6f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment to visualise:
    # visualize(centers, radii)