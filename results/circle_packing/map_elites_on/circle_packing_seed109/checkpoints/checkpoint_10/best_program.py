# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles using a hexagonal lattice"""

import numpy as np


def construct_packing():
    """
    Construct a specific arrangement of 26 circles in a unit square
    that attempts to maximize the sum of their radii.

    Returns:
        Tuple of (centers, radii, sum_of_radii)
        centers: np.array of shape (26, 2) with (x, y) coordinates
        radii: np.array of shape (26) with radius of each circle
        sum_of_radii: Sum of all radii
    """
    n = 26
    centers = np.empty((n, 2))

    # Hexagonal lattice parameters
    # Distance between rows (vertical spacing) and between circles in a row (horizontal spacing)
    # chosen to fit 26 circles inside the unit square
    s_vert = 0.32
    s_horiz = 0.32
    offset = s_horiz / 2

    # Build rows until we have enough circles
    y = s_vert / 2
    idx = 0
    while idx < n:
        # Determine number of circles in this row
        if (int((y - s_vert / 2) / s_vert) % 2) == 0:
            # Even row: full
            x_start = s_horiz / 2
        else:
            # Odd row: offset by half spacing
            x_start = offset
        x = x_start
        while x <= 1 - s_horiz / 2 and idx < n:
            centers[idx] = [x, y]
            idx += 1
            x += s_horiz
        y += s_vert

    # Ensure all centers are strictly inside the unit square
    centers = np.clip(centers, 1e-6, 1 - 1e-6)

    # Compute maximal radii for this configuration
    radii = compute_max_radii(centers)

    return centers, radii, radii.sum()


def compute_max_radii(centers):
    """
    Compute the maximum possible radii for each circle position
    such that they don't overlap and stay within the unit square.

    Args:
        centers: np.array of shape (n, 2) with (x, y) coordinates

    Returns:
        np.array of shape (n) with radius of each circle
    """
    n = centers.shape[0]
    # Initial radii limited by distance to borders
    radii = np.minimum(np.minimum(centers[:, 0], 1 - centers[:, 0]),
                       np.minimum(centers[:, 1], 1 - centers[:, 1]))

    # Iteratively enforce non‑overlap constraints
    # This simple relaxation converges quickly for the chosen lattice
    for _ in range(10):
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centers[i] - centers[j])
                if radii[i] + radii[j] > d:
                    # Reduce the larger radius proportionally
                    if radii[i] > radii[j]:
                        radii[i] = d * radii[i] / (radii[i] + radii[j])
                    else:
                        radii[j] = d * radii[j] / (radii[i] + radii[j])

    return radii


# EVOLVE-BLOCK-END


# This part remains fixed (not evolved)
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


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment to visualize:
    # visualize(centers, radii)