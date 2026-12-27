# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles – improved version"""

import numpy as np

# ------------------------------------------------------------------
# Geometry helpers
# ------------------------------------------------------------------
def _dist(a, b):
    """Euclidean distance between two points."""
    return np.hypot(a[0] - b[0], a[1] - b[1])

def _border_radius(x, y):
    """Maximum radius that keeps a circle with centre (x,y) inside the unit square."""
    return min(x, y, 1 - x, 1 - y)

# ------------------------------------------------------------------
# Packing construction
# ------------------------------------------------------------------
def construct_packing():
    """
    Construct a specific arrangement of 26 circles in a unit square
    that attempts to maximize the sum of their radii.

    Returns:
        centers (np.ndarray): shape (26, 2) – (x, y) coordinates
        radii   (np.ndarray): shape (26,) – radii of each circle
        sum_radii (float): sum of all radii
    """
    n = 26
    centers = np.zeros((n, 2))

    # 1. Place a large central circle
    centers[0] = [0.5, 0.5]

    # 2. First ring – 8 circles, radius 0.28 from centre
    r1 = 0.28
    for i in range(8):
        ang = 2 * np.pi * i / 8
        centers[i + 1] = [0.5 + r1 * np.cos(ang), 0.5 + r1 * np.sin(ang)]

    # 3. Second ring – 16 circles, radius 0.46 from centre
    r2 = 0.46
    for i in range(16):
        ang = 2 * np.pi * i / 16
        centers[i + 9] = [0.5 + r2 * np.cos(ang), 0.5 + r2 * np.sin(ang)]

    # Clip centres to keep them strictly inside the unit square
    centers = np.clip(centers, 0.01, 0.99)

    # 4. Compute the largest admissible radii
    radii = _max_radii(centers)

    return centers, radii, radii.sum()


def _max_radii(centers):
    """
    Compute the maximum possible radii for each circle position
    such that they don't overlap and stay within the unit square.

    The algorithm uses an iterative proportional reduction:
    - Initialise each radius to its border limit.
    - Repeatedly enforce pairwise non‑overlap by scaling radii
      proportionally until convergence.
    """
    n = centers.shape[0]
    radii = np.array([_border_radius(*c) for c in centers], dtype=float)

    # Iterative relaxation
    for _ in range(1000):  # safety cap
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                d = _dist(centers[i], centers[j])
                if radii[i] + radii[j] > d:
                    # Scale both radii proportionally
                    scale = d / (radii[i] + radii[j])
                    new_i, new_j = radii[i] * scale, radii[j] * scale
                    if new_i < radii[i] or new_j < radii[j]:
                        radii[i], radii[j] = new_i, new_j
                        changed = True
        if not changed:
            break
    return radii


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------
def run_packing():
    """Run the circle packing constructor for n=26."""
    return construct_packing()


def visualize(centers, radii):
    """Visualise the packing using matplotlib."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True)

    for i, (c, r) in enumerate(zip(centers, radii)):
        ax.add_patch(Circle(c, r, alpha=0.5))
        ax.text(c[0], c[1], str(i), ha="center", va="center")

    plt.title(f"Circle Packing (n={len(centers)}, sum={radii.sum():.6f})")
    plt.show()


# ------------------------------------------------------------------
# Main guard
# ------------------------------------------------------------------
if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii}")
    visualize(centers, radii)
# EVOLVE-BLOCK-END