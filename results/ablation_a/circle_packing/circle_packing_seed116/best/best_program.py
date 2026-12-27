# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles with improved radius relaxation"""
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

    # A compact hexagonal-like layout with a central circle
    centers[0] = [0.5, 0.5]
    # 8 circles around the centre
    for i in range(8):
        angle = 2 * np.pi * i / 8
        centers[i + 1] = [0.5 + 0.28 * np.cos(angle), 0.5 + 0.28 * np.sin(angle)]
    # 16 circles in an outer ring
    for i in range(16):
        angle = 2 * np.pi * i / 16
        centers[i + 9] = [0.5 + 0.62 * np.cos(angle), 0.5 + 0.62 * np.sin(angle)]

    # Ensure all centres lie strictly inside the unit square
    centers = np.clip(centers, 0.0, 1.0)

    # Compute radii with an iterative relaxation scheme
    radii = compute_max_radii(centers)

    return centers, radii, radii.sum()


def compute_max_radii(centers, iterations=10):
    """
    Compute the maximum possible radii for each circle position
    such that they don't overlap and stay within the unit square.
    Uses an iterative relaxation to push radii towards optimal values.

    Args:
        centers: np.array of shape (n, 2) with (x, y) coordinates
        iterations: number of relaxation passes

    Returns:
        np.array of shape (n) with radius of each circle
    """
    n = centers.shape[0]
    # Initial radii limited by borders
    radii = np.minimum(np.minimum(centers[:, 0], 1 - centers[:, 0]),
                       np.minimum(centers[:, 1], 1 - centers[:, 1]))

    for _ in range(iterations):
        # Pairwise constraints
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centers[i] - centers[j])
                if radii[i] + radii[j] > d:
                    # Scale down both radii proportionally
                    scale = d / (radii[i] + radii[j])
                    radii[i] *= scale
                    radii[j] *= scale
    return radii


# EVOLVE-BLOCK-END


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

    for i, (c, r) in enumerate(zip(centers, radii)):
        circle = Circle(c, r, alpha=0.5)
        ax.add_patch(circle)
        ax.text(c[0], c[1], str(i), ha="center", va="center")

    plt.title(f"Circle Packing (n={len(centers)}, sum={radii.sum():.6f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment to visualize:
    # visualize(centers, radii)