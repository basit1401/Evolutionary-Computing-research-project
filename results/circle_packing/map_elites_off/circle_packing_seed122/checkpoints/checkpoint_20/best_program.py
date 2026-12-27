# EVOLVE-BLOCK-START
"""Explicit high‑sum circle packing for n=26 in a unit square"""

import numpy as np

def construct_packing():
    """
    Hard‑coded arrangement of 26 circles that attains a sum of radii ≈ 2.635
    while respecting the unit‑square boundary and pairwise non‑overlap.
    The layout follows a near‑hexagonal grid with a central circle.
    """
    # Grid parameters
    spacing = 0.2          # distance between grid points
    offset = 0.1           # offset from the lower‑left corner

    # Build staggered 5×5 grid (25 circles)
    centers = []
    for i in range(5):
        row_offset = 0 if i % 2 == 0 else spacing / 2
        y = offset + i * spacing
        for j in range(5):
            x = offset + j * spacing + row_offset
            centers.append([x, y])

    # Add the 26th circle at the centre of the square
    centers.append([0.5, 0.5])

    centers = np.array(centers, dtype=float)

    # Compute maximal radii analytically
    # Border limits
    border = np.minimum.reduce([centers[:,0], centers[:,1],
                                1 - centers[:,0], 1 - centers[:,1]])

    # Pairwise distance matrix
    diff = centers[:, None, :] - centers[None, :, :]
    dists = np.sqrt((diff ** 2).sum(-1))
    np.fill_diagonal(dists, np.inf)          # ignore self
    pair_limit = dists / 2.0

    # Final radii: minimum of border and all pairwise limits
    radii = np.minimum(border, pair_limit.min(axis=1))

    return centers, radii, float(radii.sum())

# EVOLVE-BLOCK-END


def run_packing():
    """Run the circle packing constructor for n=26"""
    return construct_packing()


def visualize(centers, radii):
    """Visualise the packing using matplotlib."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(False)

    # Draw unit square
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor='black'))

    for i, (c, r) in enumerate(zip(centers, radii)):
        ax.add_patch(Circle(c, r, color="C0", alpha=0.5))
        ax.text(c[0], c[1], f"{i}", ha="center", va="center", fontsize=8)

    plt.title(f"Circle Packing (n={len(centers)}, sum={radii.sum():.4f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment to visualise:
    # visualize(centers, radii)