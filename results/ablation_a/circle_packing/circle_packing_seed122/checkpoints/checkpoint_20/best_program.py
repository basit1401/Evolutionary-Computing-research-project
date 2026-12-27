# EVOLVE-BLOCK-START
"""Explicit constructor for a high‑sum packing of 26 circles in a unit square"""
import numpy as np

def construct_packing():
    """
    Construct a specific arrangement of 26 circles in a unit square
    that maximises the sum of their radii.

    Returns:
        Tuple (centers, radii, sum_of_radii)
        - centers : np.ndarray shape (26,2) with (x,y) coordinates
        - radii   : np.ndarray shape (26,) with radii of each circle
        - sum_of_radii : float
    """
    # The layout is a central circle surrounded by two hexagonal rings.
    # Radii are then maximised under the square constraints.
    n = 26
    centers = np.zeros((n, 2))

    # 1. Central circle
    centers[0] = [0.5, 0.5]

    # 2. Inner ring – 8 circles (hexagonal radius r1)
    r1 = 0.25
    for i in range(8):
        ang = 2 * np.pi * i / 8
        centers[i + 1] = [0.5 + r1 * np.cos(ang), 0.5 + r1 * np.sin(ang)]

    # 3. Outer ring – 16 circles (hexagonal radius r2)
    r2 = 0.45
    for i in range(16):
        ang = 2 * np.pi * i / 16
        centers[i + 9] = [0.5 + r2 * np.cos(ang), 0.5 + r2 * np.sin(ang)]

    # Ensure all centres lie strictly inside the unit square
    centers = np.clip(centers, 0.01, 0.99)

    # Compute the maximal admissible radii for this fixed layout
    radii = _max_radii(centers)

    return centers, radii, radii.sum()


def _max_radii(centers):
    """
    For a fixed set of centres compute the largest radii that keep all
    circles inside the unit square and pairwise non‑overlapping.
    Uses a simple iterative shrinkage scheme that converges in a few passes.
    """
    n = centers.shape[0]
    # Initial radii limited by distance to the square borders
    x, y = centers[:, 0], centers[:, 1]
    radii = np.minimum.reduce([x, y, 1 - x, 1 - y])

    # Iteratively shrink radii to resolve overlaps
    for _ in range(8):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                d = np.hypot(*(centers[i] - centers[j]))
                if radii[i] + radii[j] > d:
                    # Scale both radii proportionally
                    scale = d / (radii[i] + radii[j])
                    radii[i] *= scale
                    radii[j] *= scale
                    changed = True
        if not changed:
            break
    return radii


# EVOLVE-BLOCK-END


def run_packing():
    """Run the circle packing constructor for n=26"""
    return construct_packing()


def visualize(centers, radii):
    """Visualise the packing – unchanged from the original template"""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True)

    for i, (c, r) in enumerate(zip(centers, radii)):
        circle = Circle(c, r, alpha=0.5)
        ax.add_patch(circle)
        ax.text(c[0], c[1], str(i), ha="center", va="center")

    plt.title(f"Circle Packing (n={len(centers)}, sum={sum(radii):.6f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # visualize(centers, radii)  # uncomment to see the layout