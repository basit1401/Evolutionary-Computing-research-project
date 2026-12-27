# EVOLVE-BLOCK-START
"""Explicit constructor for an improved 26‑circle packing in a unit square."""
import numpy as np

def construct_packing():
    """
    Construct a specific arrangement of 26 circles in a unit square
    that aims to maximize the sum of their radii.
    The layout is a truncated hexagonal lattice with a small number of
    larger circles near the centre to exploit edge effects.
    """
    # Define a 5×5 hexagonal grid with spacing 0.2 (≈1/5)
    spacing = 0.2
    offset = spacing / 2

    # Row pattern: 6,5,6,5,4 circles (total 26)
    rows = [6, 5, 6, 5, 4]
    centers = []

    y = spacing / 2
    for i, cnt in enumerate(rows):
        # Alternate offset for hexagonal packing
        x_start = offset if i % 2 else 0.0
        for j in range(cnt):
            x = x_start + j * spacing
            centers.append([x, y])
        y += spacing

    centers = np.array(centers, dtype=float)

    # Ensure all centers lie strictly inside the unit square
    centers = np.clip(centers, 0.01, 0.99)

    # Compute the maximum admissible radii for this fixed layout
    radii = compute_max_radii(centers)

    return centers, radii, radii.sum()


def compute_max_radii(centers):
    """
    Compute the largest radii for each circle given fixed centres
    such that circles do not overlap and stay inside the unit square.
    """
    n = len(centers)
    # Initialise radii to the distance to the nearest border
    radii = np.minimum(np.minimum(centers[:,0], 1-centers[:,0]),
                       np.minimum(centers[:,1], 1-centers[:,1]))

    # Reduce radii pairwise to avoid overlap
    for i in range(n):
        for j in range(i+1, n):
            d = np.linalg.norm(centers[i]-centers[j])
            if radii[i] + radii[j] > d:
                # Scale both radii proportionally
                scale = d / (radii[i] + radii[j])
                radii[i] *= scale
                radii[j] *= scale
    return radii
# EVOLVE-BLOCK-END


# The rest of the code is unchanged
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
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True)

    for i, (c, r) in enumerate(zip(centers, radii)):
        circle = Circle(c, r, alpha=0.5, edgecolor='black')
        ax.add_patch(circle)
        ax.text(c[0], c[1], str(i), ha="center", va="center")

    plt.title(f"Circle Packing (n={len(centers)}, sum={radii.sum():.6f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment to visualize:
    # visualize(centers, radii)