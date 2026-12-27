# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles with improved radius optimisation"""

import numpy as np

# ------------------------------------------------------------------
# Helper: iterate until no overlaps (more accurate than single pass)
# ------------------------------------------------------------------
def refine_radii(centers, initial_radii, max_iter=100, tol=1e-6):
    """Iteratively shrink radii to avoid overlaps while staying inside the square."""
    radii = initial_radii.copy()
    n = len(centers)

    for _ in range(max_iter):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centers[i] - centers[j])
                if radii[i] + radii[j] > d:
                    # shrink proportionally
                    scale = d / (radii[i] + radii[j])
                    new_i = radii[i] * scale
                    new_j = radii[j] * scale
                    if new_i < radii[i] - tol:
                        radii[i] = new_i
                        changed = True
                    if new_j < radii[j] - tol:
                        radii[j] = new_j
                        changed = True
        if not changed:
            break
    return radii


# ------------------------------------------------------------------
# Main constructor
# ------------------------------------------------------------------
def construct_packing():
    """
    Construct a specific arrangement of 26 circles in a unit square
    that attempts to maximize the sum of their radii.

    Returns:
        Tuple of (centers, radii, sum_of_radii)
    """
    n = 26
    centers = np.zeros((n, 2))

    # Arrange circles in a near‑hexagonal lattice inside the unit square.
    # 6 layers: 1 + 8 + 12 + 5 (total 26)
    # Layer 0: centre
    centers[0] = [0.5, 0.5]

    # Layer 1: 8 circles at radius 0.25
    r1 = 0.25
    for k in range(8):
        angle = 2 * np.pi * k / 8
        centers[1 + k] = [0.5 + r1 * np.cos(angle), 0.5 + r1 * np.sin(angle)]

    # Layer 2: 12 circles at radius 0.4
    r2 = 0.4
    for k in range(12):
        angle = 2 * np.pi * k / 12
        centers[9 + k] = [0.5 + r2 * np.cos(angle), 0.5 + r2 * np.sin(angle)]

    # Layer 3: 5 circles at radius 0.55 (one missing to keep 26)
    r3 = 0.55
    for k in range(5):
        angle = 2 * np.pi * k / 5 + np.pi / 5  # offset by half‑step
        centers[21 + k] = [0.5 + r3 * np.cos(angle), 0.5 + r3 * np.sin(angle)]

    # Clip to keep centers strictly inside the unit square
    centers = np.clip(centers, 0.01, 0.99)

    # Initial radii limited by borders
    radii = np.array([min(c[0], c[1], 1 - c[0], 1 - c[1]) for c in centers])

    # Refine radii to avoid overlaps
    radii = refine_radii(centers, radii)

    return centers, radii, radii.sum()


# EVOLVE-BLOCK-END

# ------------------------------------------------------------------
# Fixed part – unchanged API
# ------------------------------------------------------------------
def run_packing():
    """Run the circle packing constructor for n=26"""
    return construct_packing()


def visualize(centers, radii):
    """Visualise the packing (unchanged)"""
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

    plt.title(f"Circle Packing (n={len(centers)}, sum={sum(radii):.6f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment to visualise:
    # visualize(centers, radii)