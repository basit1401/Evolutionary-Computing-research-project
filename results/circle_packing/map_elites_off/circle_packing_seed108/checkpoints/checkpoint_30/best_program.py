# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles"""

import numpy as np


def construct_packing():
    """
    Construct a specific arrangement of 26 circles in a unit square
    that attempts to maximize the sum of their radii.

    Returns:
        Tuple of (centers, radii, sum_of_radii)
        centers: np.array of shape (26, 2) with (x, y) coordinates
        radii: np.array of shape (26) with radius of each circle
        sum_of_radii: Sum of all radii
    """
    n = 26
    centers = np.zeros((n, 2))

    # --- 3‑ring hexagonal layout ---------------------------------
    # 1. Center circle
    centers[0] = [0.5, 0.5]

    # 2. First ring – 12 circles (hexagonal, 6 + 6)
    r1 = 0.22
    for i in range(12):
        angle = 2 * np.pi * i / 12
        centers[i + 1] = [0.5 + r1 * np.cos(angle), 0.5 + r1 * np.sin(angle)]

    # 3. Second ring – 13 circles (hexagonal, 6 + 6 + 1)
    r2 = 0.42
    for i in range(13):
        angle = 2 * np.pi * i / 13
        centers[i + 13] = [0.5 + r2 * np.cos(angle), 0.5 + r2 * np.sin(angle)]

    # Clip to keep centers well inside the unit square
    centers = np.clip(centers, 0.02, 0.98)

    # Compute admissible radii for this layout
    radii = compute_max_radii(centers)

    return centers, radii, radii.sum()


def compute_max_radii(centers):
    """
    Compute the maximum possible radii for each circle position
    such that they don't overlap and stay within the unit square.

    This routine starts from the border limits and then iteratively
    rescales any violating pair until all constraints are satisfied.
    """
    n = centers.shape[0]
    radii = np.ones(n)

    # 1. Border constraints
    for i in range(n):
        x, y = centers[i]
        radii[i] = min(x, y, 1 - x, 1 - y)

    # 2. Pairwise constraints – iterative relaxation
    # We perform several passes to ensure convergence.
    for _ in range(15):
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centers[i] - centers[j])
                if radii[i] + radii[j] > d:
                    scale = d / (radii[i] + radii[j])
                    radii[i] *= scale
                    radii[j] *= scale
    return radii


# EVOLVE-BLOCK-END


# -------------------------------------------------------------
# The following functions are unchanged – they provide the
# public interface and a simple visualisation tool.
# -------------------------------------------------------------
def run_packing():
    """Run the circle packing constructor for n=26"""
    return construct_packing()


def visualize(centers, radii):
    """
    Visualise the circle packing.

    Parameters
    ----------
    centers : np.ndarray
        Array of shape (26, 2) with circle centres.
    radii : np.ndarray
        Array of shape (26,) with circle radii.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True)

    for i, (c, r) in enumerate(zip(centers, radii)):
        circ = Circle(c, r, alpha=0.5, edgecolor="k")
        ax.add_patch(circ)
        ax.text(c[0], c[1], str(i), ha="center", va="center", fontsize=8)

    ax.set_title(f"Circle Packing (n={len(centers)}, sum={radii.sum():.6f})")
    plt.show()


if __name__ == "__main__":
    ctrs, rs, s = run_packing()
    print(f"Sum of radii: {s:.6f}")
    # Uncomment to visualise:
    # visualize(ctrs, rs)