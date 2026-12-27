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
    # Hexagonal lattice parameters
    r = 0.08  # radius of each circle
    step = 2 * r          # horizontal spacing
    vert_step = np.sqrt(3) * r  # vertical spacing between rows

    # Define row lengths (5,5,6,5,5) to reach 26 circles
    row_lengths = [5, 5, 6, 5, 5]
    # Compute y positions for each row
    y_start = r  # start at radius from bottom
    y_positions = [y_start + i * vert_step for i in range(len(row_lengths))]

    centers = []
    for row_idx, (length, y) in enumerate(zip(row_lengths, y_positions)):
        # x offset for staggered rows
        x_offset = r if row_idx % 2 == 0 else r + step / 2
        for col in range(length):
            x = x_offset + col * step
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
        circle = Circle(center, radius, alpha=0.5, edgecolor="black")
        ax.add_patch(circle)
        ax.text(center[0], center[1], str(i), ha="center", va="center")

    plt.title(f"Circle Packing (n={len(centers)}, sum={sum(radii):.6f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii}")
    # Uncomment to visualize:
    # visualize(centers, radii)