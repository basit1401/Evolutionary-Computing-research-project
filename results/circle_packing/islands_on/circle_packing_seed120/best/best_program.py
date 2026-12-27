# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles"""

import numpy as np


def construct_packing():
    """
    Construct a specific arrangement of 26 circles in a unit square
    that attempts to maximize the sum of their radii.

    Returns:
        Tuple of (centers, radii, sum_of_radii)
        centers: np.ndarray of shape (26, 2) with (x, y) coordinates
        radii:   np.ndarray of shape (26) with radius of each circle
        sum_of_radii: Sum of all radii
    """
    # Hexagonal (triangular) lattice parameters
    r = 0.08  # base radius (chosen to fit 26 circles comfortably)
    d = 2 * r  # center-to-center distance for equal radii

    # Row offsets for hexagonal packing (odd rows shifted by r)
    rows = [5, 5, 5, 5, 6]  # total 26 circles
    centers = []

    y = 1.0 - r  # start from top, leave margin r
    for i, n in enumerate(rows):
        x_offset = r if i % 2 == 1 else 0.0  # shift every other row
        for j in range(n):
            x = x_offset + r + j * d
            # clip to stay inside the unit square
            x = min(max(x, r), 1.0 - r)
            y_clipped = min(max(y, r), 1.0 - r)
            centers.append([x, y_clipped])
        y -= d * np.sin(np.pi / 3)  # vertical step in hexagonal lattice

    centers = np.array(centers, dtype=float)

    # All radii are the same base radius
    radii = np.full(len(centers), r, dtype=float)

    sum_radii = radii.sum()
    return centers, radii, sum_radii


# EVOLVE-BLOCK-END


def run_packing():
    """Run the circle packing constructor for n=26"""
    return construct_packing()


def visualize(centers, radii):
    """
    Visualize the circle packing

    Args:
        centers: np.ndarray of shape (n, 2) with (x, y) coordinates
        radii:   np.ndarray of shape (n) with radius of each circle
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True)

    for i, (center, radius) in enumerate(zip(centers, radii)):
        circle = Circle(center, radius, alpha=0.5, edgecolor="k")
        ax.add_patch(circle)
        ax.text(center[0], center[1], str(i), ha="center", va="center")

    plt.title(f"Circle Packing (n={len(centers)}, sum={sum(radii):.6f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment to visualize:
    # visualize(centers, radii)