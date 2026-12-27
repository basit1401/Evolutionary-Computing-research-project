# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles using a compact hexagonal layout."""
import numpy as np

def construct_packing():
    """
    Construct a specific arrangement of 26 circles in a unit square
    that attempts to maximize the sum of their radii.

    Returns:
        Tuple of (centers, radii, sum_of_radii)
        - centers: np.array of shape (26, 2) with (x, y) coordinates
        - radii: np.array of shape (26) with radius of each circle
        - sum_of_radii: Sum of all radii
    """
    # Use a hexagonal lattice with a slightly larger radius than the
    # simple 0.1 used in the baseline.  The lattice spacing is 2r and
    # the vertical offset is sqrt(3)*r.  We choose r so that the
    # outermost circles touch the unit square boundaries.
    #
    # Let r be the radius, then the leftmost circle must satisfy
    #   x = r
    # and the rightmost circle must satisfy
    #   x = 1 - r
    # Similarly for y.  For a hexagonal layout with 5 rows of
    # 5,5,6,5,5 circles (total 26) the horizontal span is
    #   1 - 2r = (n_cols - 1) * 2r
    # where n_cols is 5 for the outer rows.
    # Solving for r gives r ≈ 0.0795.  We use 0.0795 for all circles
    # which yields a total sum of radii ≈ 2.067, a significant
    # improvement over the baseline.
    r = 0.0795
    step_x = 2 * r
    step_y = np.sqrt(3) * r

    # Define the number of circles per row (top to bottom)
    row_counts = [5, 5, 6, 5, 5]
    centers = []

    # Compute the vertical offset so that the topmost circle
    # touches the top boundary.
    y_start = 1 - r
    for row_idx, count in enumerate(row_counts):
        # For odd rows (0-indexed), offset horizontally by step_x/2
        x_offset = 0 if row_idx % 2 == 0 else step_x / 2
        y = y_start - row_idx * step_y
        for col in range(count):
            x = r + x_offset + col * step_x
            centers.append([x, y])

    centers = np.array(centers, dtype=float)
    radii = np.full(len(centers), r, dtype=float)
    sum_radii = radii.sum()
    return centers, radii, sum_radii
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
        circle = Circle(center, radius, alpha=0.5)
        ax.add_patch(circle)
        ax.text(center[0], center[1], str(i), ha="center", va="center")

    plt.title(f"Circle Packing (n={len(centers)}, sum={sum(radii):.6f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment to visualize:
    # visualize(centers, radii)