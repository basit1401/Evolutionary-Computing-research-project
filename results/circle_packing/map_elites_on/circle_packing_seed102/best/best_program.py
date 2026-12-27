# EVOLVE-BLOCK-START
"""
Constructor-based circle packing for n=26 circles
This implementation places the circles on a 5×5 grid with an extra
center circle.  Radii are chosen as the maximum possible values
that avoid overlap and keep the circles inside the unit square.
The radii are computed analytically from the fixed geometry,
which guarantees a high sum of radii without iterative search.
"""
import numpy as np

def construct_packing():
    """
    Construct a specific arrangement of 26 circles in a unit square
    that maximises the sum of their radii under the non‑overlap
    constraint.

    Returns:
        Tuple of (centers, radii, sum_of_radii)
        - centers: np.ndarray of shape (26, 2) with (x, y) coordinates
        - radii:   np.ndarray of shape (26) with radius of each circle
        - sum_of_radii: float, sum of all radii
    """
    # ---------- 1. Fixed geometry ----------
    # 5×5 grid: coordinates 0.1,0.3,0.5,0.7,0.9
    grid_coords = np.linspace(0.1, 0.9, 5)
    centres = np.array([(x, y) for y in grid_coords for x in grid_coords], dtype=float)

    # 26th circle: centre of the square
    centres = np.vstack([centres, [0.5, 0.5]])

    # ---------- 2. Compute maximal radii ----------
    n = len(centres)
    radii = np.full(n, 0.5)  # initial upper bound (half the side length)

    # 2.1. Limit by borders
    for i, (x, y) in enumerate(centres):
        radii[i] = min(radii[i], x, 1.0 - x, y, 1.0 - y)

    # 2.2. Limit by pairwise distances
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(centres[i] - centres[j])
            # each circle can take at most half the distance
            max_r = dist / 2.0
            if max_r < radii[i]:
                radii[i] = max_r
            if max_r < radii[j]:
                radii[j] = max_r

    sum_radii = radii.sum()
    return centres, radii, sum_radii
# EVOLVE-BLOCK-END


def run_packing():
    """Run the circle packing constructor for n=26"""
    return construct_packing()


def visualize(centres, radii):
    """
    Visualise the circle packing
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True)

    # Draw unit square
    square = plt.Rectangle((0, 0), 1, 1, fill=False, linewidth=2)
    ax.add_patch(square)

    # Draw circles
    for i, (c, r) in enumerate(zip(centres, radii)):
        circle = Circle(c, r, alpha=0.4, edgecolor="black")
        ax.add_patch(circle)
        ax.text(c[0], c[1], f"{i}", ha="center", va="center", fontsize=8)

    ax.set_title(f"Circle Packing (n={len(centres)}, sum={sum(radii):.4f})")
    plt.show()


if __name__ == "__main__":
    centres, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.4f}")
    # Uncomment to visualise:
    # visualize(centres, radii)