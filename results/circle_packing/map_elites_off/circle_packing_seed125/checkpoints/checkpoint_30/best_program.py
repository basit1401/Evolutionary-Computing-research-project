# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles with a hexagonal layout"""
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
    # Hexagonal (triangular) lattice parameters
    step = 0.2                     # horizontal spacing
    offset = step / 2.0            # vertical offset for every other row
    rows, cols = 5, 5              # 5x5 grid gives 25 circles
    centers = []

    # Build a 5x5 hexagonal lattice inside the unit square
    for i in range(rows):
        for j in range(cols):
            x = 0.1 + j * step
            y = 0.1 + i * step + (offset if j % 2 else 0.0)
            centers.append([x, y])

    # Add a 26th circle at the centre of the square
    centers.append([0.5, 0.5])

    centers = np.array(centers, dtype=float)

    # Compute the maximal radius for each circle:
    #   * limited by distance to the square borders
    #   * limited by half the distance to every other circle
    radii = np.full(len(centers), 0.5, dtype=float)  # start with large value

    # Border limits
    for i, c in enumerate(centers):
        radii[i] = min(radii[i], c[0], 1.0 - c[0], c[1], 1.0 - c[1])

    # Inter‑circle limits
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            dist = np.linalg.norm(centers[i] - centers[j])
            # Each circle can only occupy half of the distance
            max_allowed = dist / 2.0
            if max_allowed < radii[i]:
                radii[i] = max_allowed
            if max_allowed < radii[j]:
                radii[j] = max_allowed

    sum_radii = radii.sum()
    return centers, radii, sum_radii


# EVOLVE-BLOCK-END


def run_packing():
    """Run the circle packing constructor for n=26"""
    return construct_packing()


def visualize(centers, radii):
    """
    Visualise the circle packing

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
    ax.grid(True, which="both", ls="--", lw=0.5)

    for i, (c, r) in enumerate(zip(centers, radii)):
        circle = Circle(c, r, alpha=0.5, edgecolor="k")
        ax.add_patch(circle)
        ax.text(c[0], c[1], str(i), ha="center", va="center")

    plt.title(f"Circle Packing (n={len(centers)}, sum={sum(radii):.6f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment to visualise
    # visualize(centers, radii)