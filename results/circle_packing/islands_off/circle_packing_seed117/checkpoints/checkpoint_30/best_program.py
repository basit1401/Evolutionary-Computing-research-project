# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles with improved radius optimisation"""

import numpy as np

def construct_packing():
    """
    Construct a specific arrangement of 26 circles in a unit square
    that attempts to maximise the sum of their radii.

    Returns
    -------
    centers : np.ndarray, shape (26, 2)
        (x, y) coordinates of the circle centres.
    radii   : np.ndarray, shape (26,)
        radius of each circle.
    sum_radii : float
        Sum of all radii.
    """
    n = 26
    centers = np.zeros((n, 2))

    # ---- 1. Arrange centres in a compact hex‑like pattern  ----
    # centre
    centers[0] = [0.5, 0.5]

    # first ring – 8 circles
    for i in range(8):
        ang = 2*np.pi*i/8
        r = 0.27
        centers[1+i] = [0.5 + r*np.cos(ang), 0.5 + r*np.sin(ang)]

    # second ring – 12 circles
    for i in range(12):
        ang = 2*np.pi*i/12
        r = 0.48
        centers[9+i] = [0.5 + r*np.cos(ang), 0.5 + r*np.sin(ang)]

    # third ring – 5 circles
    for i in range(5):
        ang = 2*np.pi*i/5
        r = 0.65
        centers[21+i] = [0.5 + r*np.cos(ang), 0.5 + r*np.sin(ang)]

    # ---- 2. Clip centres to stay well inside the unit square  ----
    centers = np.clip(centers, 0.01, 0.99)

    # ---- 3. Compute radii that respect borders and pairwise distances  ----
    radii = compute_max_radii(centers)

    return centers, radii, radii.sum()


def compute_max_radii(centers, max_iter=50, eps=1e-6):
    """
    Compute the largest radii for a fixed set of centres.

    Parameters
    ----------
    centers : np.ndarray, shape (n, 2)
    max_iter : int
        Maximum number of scaling iterations.
    eps : float
        Convergence tolerance.

    Returns
    -------
    radii : np.ndarray, shape (n,)
    """
    n = centers.shape[0]
    # initial radii limited by the borders
    radii = np.array([min(x, y, 1-x, 1-y) for x, y in centers])

    # pairwise distance matrix
    dists = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)

    for _ in range(max_iter):
        prev = radii.copy()
        # For every pair, enforce r_i + r_j <= d_ij
        for i in range(n):
            for j in range(i+1, n):
                if radii[i] + radii[j] > dists[i, j]:
                    # shrink both proportionally
                    scale = dists[i, j] / (radii[i] + radii[j])
                    radii[i] *= scale
                    radii[j] *= scale
        if np.max(np.abs(radii - prev)) < eps:
            break
    return radii


# EVOLVE-BLOCK-END


def run_packing():
    """Run the circle packing constructor for n=26"""
    return construct_packing()


def visualize(centers, radii):
    """
    Visualise the circle packing.

    Parameters
    ----------
    centers : np.ndarray, shape (n, 2)
    radii   : np.ndarray, shape (n,)
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True, ls=":")

    for i, (c, r) in enumerate(zip(centers, radii)):
        circ = Circle(c, r, alpha=0.5, edgecolor="k")
        ax.add_patch(circ)
        ax.text(c[0], c[1], str(i), ha="center", va="center")

    ax.set_title(f"Circle Packing (n={len(centers)}, sum={radii.sum():.4f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment to visualise
    # visualize(centers, radii)