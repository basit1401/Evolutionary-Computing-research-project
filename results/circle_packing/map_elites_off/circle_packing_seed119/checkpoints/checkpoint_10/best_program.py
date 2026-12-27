# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles"""

import numpy as np

# --------------------------------------------------------------------------- #
# 1.  Construct a dense hexagonal lattice inside the unit square
# 2.  Compute radii by greedy packing: each circle takes the largest radius that
#     does not touch the square borders or any previously placed circle.
# --------------------------------------------------------------------------- #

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
    # --------------------------------------------------------------------- #
    # 1. Generate a hexagonal lattice that comfortably fits in the unit square
    # --------------------------------------------------------------------- #
    # Hexagonal spacing: 1 / (sqrt(3)*k) where k is the number of rows
    k_rows = 5
    k_cols = 6
    horiz_spacing = 1.0 / k_cols
    vert_spacing = np.sqrt(3) * horiz_spacing / 2

    # Build centers row by row
    centers = []
    for r in range(k_rows):
        y = (r + 0.5) * vert_spacing
        if y > 1 - 0.5 * vert_spacing:
            break
        offset = (r % 2) * horiz_spacing / 2
        for c in range(k_cols):
            x = (c + 0.5) * horiz_spacing + offset
            if x > 1 - 0.5 * horiz_spacing:
                break
            centers.append([x, y])

    centers = np.array(centers, dtype=float)

    # Truncate to exactly 26 circles
    if len(centers) > 26:
        centers = centers[:26]
    elif len(centers) < 26:
        # Pad with corners if necessary (unlikely for 26)
        raise RuntimeError("Unable to generate 26 centers")

    # --------------------------------------------------------------------- #
    # 2. Greedy radius assignment
    # --------------------------------------------------------------------- #
    radii = np.full(len(centers), 1.0, dtype=float)

    # First clip by borders
    for i, (x, y) in enumerate(centers):
        radii[i] = min(x, y, 1 - x, 1 - y)

    # Then enforce pairwise non‑overlap in the order of the list
    for i in range(len(centers)):
        for j in range(i):
            dist = np.linalg.norm(centers[i] - centers[j])
            # The two circles must satisfy r_i + r_j <= dist
            if radii[i] + radii[j] > dist:
                radii[i] = max(0.0, dist - radii[j])

    sum_radii = radii.sum()
    return centers, radii, sum_radii


# --------------------------------------------------------------------------- #
# Helper functions (unchanged from original)
# --------------------------------------------------------------------------- #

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
        circle = Circle(center, radius, alpha=0.5)
        ax.add_patch(circle)
        ax.text(center[0], center[1], str(i), ha="center", va="center")

    plt.title(f"Circle Packing (n={len(centers)}, sum={radii.sum():.6f})")
    plt.show()


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment to visualize:
    # visualize(centers, radii)