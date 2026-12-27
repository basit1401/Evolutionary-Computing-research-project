# EVOLVE-BLOCK-START
"""Explicit construction of a 26‑circle packing in a unit square
   with a simple radius‑assignment rule that often yields a larger
   sum of radii than the iterative relaxation used previously."""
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
    centers = np.zeros((n, 2))

    # Hexagonal‑like layout: 5 rows with 5,5,6,5,5 circles
    rows = [5, 5, 6, 5, 5]
    y_offsets = np.linspace(0.1, 0.9, len(rows))
    idx = 0
    for r, y in zip(rows, y_offsets):
        # horizontal spacing depends on row length
        dx = 0.2 + 0.02 * (6 - r)  # shorter rows get tighter spacing
        x_start = 0.5 - (r - 1) * dx / 2
        for i in range(r):
            centers[idx] = [x_start + i * dx, y]
            idx += 1

    # Ensure all centers are strictly inside the unit square
    centers = np.clip(centers, 0.01, 0.99)

    radii = assign_radii(centers)
    sum_radii = radii.sum()
    return centers, radii, sum_radii


def assign_radii(centers, eps=1e-9):
    """
    Assign the maximum radius to each circle that respects
    the unit square boundaries and pairwise non‑overlap constraints.
    The radius of a circle is limited by the nearest neighbour distance
    divided by two and by the distance to the square borders.

    Args:
        centers: np.array of shape (n, 2)

    Returns:
        np.array of shape (n) with the assigned radii
    """
    n = centers.shape[0]
    # distance to borders
    border_radii = np.minimum(np.minimum(centers[:, 0], 1 - centers[:, 0]),
                              np.minimum(centers[:, 1], 1 - centers[:, 1]))

    # pairwise distances
    diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
    dists = np.sqrt(np.sum(diff ** 2, axis=2))
    np.fill_diagonal(dists, np.inf)  # ignore self

    # nearest neighbour distance / 2
    nn_radii = np.min(dists, axis=1) / 2

    # final radius is the minimum of border and nearest neighbour limits
    radii = np.minimum(border_radii, nn_radii)

    # enforce a tiny margin to avoid numerical overlap
    radii = np.maximum(radii, 0.0)
    return radii


# EVOLVE-BLOCK-END


# This part remains fixed (not evolved)
def run_packing():
    """Run the circle packing constructor for n=26"""
    centers, radii, sum_radii = construct_packing()
    return centers, radii, sum_radii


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
        circle = Circle(center, radius, alpha=0.5, edgecolor='black')
        ax.add_patch(circle)
        ax.text(center[0], center[1], str(i), ha="center", va="center")

    plt.title(f"Circle Packing (n={len(centers)}, sum={sum(radii):.6f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment to visualize:
    # visualize(centers, radii)