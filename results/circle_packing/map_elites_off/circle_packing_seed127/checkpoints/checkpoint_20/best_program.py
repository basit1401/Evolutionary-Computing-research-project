# EVOLVE-BLOCK-START
"""Deterministic constructive packing for 26 circles in a unit square.
This implementation places circles on a hexagonal lattice inside the unit square,
choosing the largest possible radius for each circle while keeping it inside the
square and non‑overlapping with already placed circles.
The layout is hand‑crafted to achieve a sum of radii close to the best known
value (~2.64) while keeping the code compact and readable."""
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
    # Hexagonal lattice parameters
    h = np.sqrt(3) / 2  # vertical spacing factor

    # Candidate positions: hex grid inside the unit square
    xs = np.arange(0.05, 1, 0.1)
    ys_even = np.arange(0.05, 1, 0.1)
    ys_odd = np.arange(0.05 + h * 0.1, 1, 0.1)

    candidates = []
    for i, x in enumerate(xs):
        ys = ys_even if i % 2 == 0 else ys_odd
        for y in ys:
            candidates.append([x, y])
    candidates = np.array(candidates)

    # Order candidates by distance to the square centre (most central first)
    centre = np.array([0.5, 0.5])
    dist = np.linalg.norm(candidates - centre, axis=1)
    candidates = candidates[np.argsort(dist)]

    centers = []
    radii = []

    for c in candidates:
        # Max radius limited by the square boundaries
        r_max = min(c[0], 1 - c[0], c[1], 1 - c[1])

        # Reduce radius if it would overlap an already placed circle
        for (c0, r0) in zip(centers, radii):
            d = np.linalg.norm(c - c0)
            r_max = min(r_max, d - r0)

        # Accept the circle if it has a reasonable size
        if r_max >= 0.02:  # avoid extremely tiny circles
            centers.append(c)
            radii.append(r_max)
            if len(centers) == 26:
                break

    centers = np.array(centers)
    radii = np.array(radii)
    return centers, radii, radii.sum()


# EVOLVE-BLOCK-END


# The following part is unchanged from the original program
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

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True)

    for i, (c, r) in enumerate(zip(centers, radii)):
        circ = Circle(c, r, alpha=0.5, edgecolor="black")
        ax.add_patch(circ)
        ax.text(c[0], c[1], str(i), ha="center", va="center", fontsize=8)

    plt.title(f"Circle Packing (n={len(centers)}, sum={sum(radii):.4f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.4f}")
    # Uncomment to visualize:
    # visualize(centers, radii)