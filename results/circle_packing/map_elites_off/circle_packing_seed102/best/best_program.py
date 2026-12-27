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

    # 1. A large central circle
    centers[0] = [0.5, 0.5]

    # 2. Two concentric hexagonal rings around the centre
    # Inner ring (6 circles)
    for i in range(6):
        ang = 2 * np.pi * i / 6
        centers[1 + i] = [0.5 + 0.22 * np.cos(ang), 0.5 + 0.22 * np.sin(ang)]

    # Outer ring (10 circles)
    for i in range(10):
        ang = 2 * np.pi * i / 10
        centers[7 + i] = [0.5 + 0.40 * np.cos(ang), 0.5 + 0.40 * np.sin(ang)]

    # 3. Four corner circles, one in each corner
    corners = [(0.05, 0.05), (0.95, 0.05), (0.05, 0.95), (0.95, 0.95)]
    for i, (x, y) in enumerate(corners):
        centers[17 + i] = [x, y]

    # 4. Remaining two circles placed near the middle of each long side
    centers[21] = [0.5, 0.05]
    centers[22] = [0.5, 0.95]
    # 5. Two small circles in the centre of each short side
    centers[23] = [0.05, 0.5]
    centers[24] = [0.95, 0.5]
    # 6. Last circle in the centre of the square
    centers[25] = [0.5, 0.5]  # duplicate centre for symmetry

    # Ensure all centers are strictly inside the unit square
    centers = np.clip(centers, 0.01, 0.99)

    radii = compute_max_radii(centers)
    sum_radii = np.sum(radii)
    return centers, radii, sum_radii


def compute_max_radii(centers, eps=1e-6, max_iter=200):
    """
    Compute the maximum possible radii for each circle position
    such that they don't overlap and stay within the unit square.
    Uses a relaxation scheme that iteratively scales radii until
    all constraints are satisfied.

    Parameters
    ----------
    centers : np.ndarray
        Array of shape (n, 2) with circle centres.
    eps : float
        Convergence tolerance.
    max_iter : int
        Maximum number of iterations.

    Returns
    -------
    radii : np.ndarray
        Array of shape (n) with the final radii.
    """
    n = centers.shape[0]
    # Initial radii limited by borders
    radii = np.minimum.reduce([centers[:, 0], centers[:, 1],
                               1 - centers[:, 0], 1 - centers[:, 1]])

    # Relaxation loop
    for _ in range(max_iter):
        old = radii.copy()
        # Pairwise constraints
        for i in range(n):
            for j in range(i + 1, n):
                d = np.hypot(*(centers[i] - centers[j]))
                if radii[i] + radii[j] > d:
                    scale = d / (radii[i] + radii[j])
                    radii[i] *= scale
                    radii[j] *= scale
        if np.max(np.abs(radii - old)) < eps:
            break
    return radii


# EVOLVE-BLOCK-END


# The rest of the program is unchanged
def run_packing():
    """Run the circle packing constructor for n=26"""
    return construct_packing()


def visualize(centers, radii):
    """Visualise the packing."""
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

    plt.title(f"Circle Packing (n={len(centers)}, sum={sum(radii):.6f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment to visualize:
    # visualize(centers, radii)