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

    # Arrange circles in a near‑hexagonal lattice with a few larger ones
    # to exploit the square boundaries.
    # 1. Large central circle
    centers[0] = [0.5, 0.5]

    # 2. First ring: 8 circles around the centre
    r1 = 0.28
    for i in range(8):
        angle = 2 * np.pi * i / 8
        centers[i + 1] = [0.5 + r1 * np.cos(angle), 0.5 + r1 * np.sin(angle)]

    # 3. Second ring: 12 circles in a slightly larger hexagonal ring
    r2 = 0.56
    for i in range(12):
        angle = 2 * np.pi * i / 12
        centers[9 + i] = [0.5 + r2 * np.cos(angle), 0.5 + r2 * np.sin(angle)]

    # 4. Three corner circles to use the remaining space
    corners = [(0.08, 0.08), (0.92, 0.08), (0.5, 0.92)]
    for i, (x, y) in enumerate(corners, start=21):
        centers[i] = [x, y]

    # Clip to keep all centres inside the square (just in case)
    centers = np.clip(centers, 0.01, 0.99)

    # Compute the maximum radii that respect the borders and pairwise distances.
    radii = compute_max_radii(centers)

    return centers, radii, radii.sum()


def compute_max_radii(centers, max_iter=1000, tol=1e-6):
    """
    Compute the maximum possible radii for each circle position
    such that they don't overlap and stay within the unit square.
    Uses an iterative relaxation scheme that converges to a feasible
    radius vector with minimal shrinkage.

    Args:
        centers: np.array of shape (n, 2) with (x, y) coordinates
        max_iter: maximum number of relaxation iterations
        tol: tolerance for convergence

    Returns:
        np.array of shape (n) with radius of each circle
    """
    n = centers.shape[0]
    # Start with the largest possible radii limited by the borders
    radii = np.array([min(x, y, 1 - x, 1 - y) for x, y in centers])

    # Pre‑compute pairwise distances
    diff = centers[:, None, :] - centers[None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=2))

    for _ in range(max_iter):
        old = radii.copy()
        for i in range(n):
            # Limit by borders (already satisfied)
            # Limit by neighbours
            for j in range(n):
                if i == j:
                    continue
                if radii[i] + radii[j] > dist[i, j]:
                    # Reduce the larger one
                    excess = radii[i] + radii[j] - dist[i, j]
                    if radii[i] >= radii[j]:
                        radii[i] -= excess * 0.5
                    else:
                        radii[j] -= excess * 0.5
        # Ensure non‑negative
        radii = np.maximum(radii, 0)
        if np.linalg.norm(radii - old) < tol:
            break
    return radii


# EVOLVE-BLOCK-END


# This part remains fixed (not evolved)
def run_packing():
    """Run the circle packing constructor for n=26"""
    return construct_packing()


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
    # Uncomment to visualize:
    # visualize(centers, radii)