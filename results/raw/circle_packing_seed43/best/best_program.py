# EVOLVE-BLOCK-START
"""Explicit constructor for 26‑circle packing in a unit square.
   The positions are chosen to resemble a hexagonal lattice with an
   additional corner circle, and the radii are computed by a
   simple relaxation scheme that maximises the sum of radii while
   respecting non‑overlap and boundary constraints."""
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
        Radii of the circles.
    sum_radii : float
        Sum of all radii.
    """
    # 5×5 hexagonal grid (spacing 0.2) gives 25 circles.
    # Add one extra circle in the lower‑left corner.
    grid = np.array([(0.1 + 0.2 * i, 0.1 + 0.2 * j)
                     for j in range(5) for i in range(5)])
    # corner circle
    corner = np.array([[0.05, 0.05]])
    centers = np.vstack([grid, corner])

    # Relax radii to maximise sum while avoiding overlap and staying inside
    radii = compute_max_radii(centers, iterations=200)

    return centers, radii, radii.sum()


def compute_max_radii(centers, iterations=100):
    """
    Compute radii by iterative relaxation.

    Parameters
    ----------
    centers : np.ndarray, shape (n, 2)
        Circle centres.
    iterations : int
        Number of relaxation sweeps.

    Returns
    -------
    radii : np.ndarray, shape (n,)
        Radii that satisfy constraints.
    """
    n = centers.shape[0]
    # Initial radii limited by borders
    radii = np.minimum.reduce([centers[:, 0], 1 - centers[:, 0],
                               centers[:, 1], 1 - centers[:, 1]])

    # Relaxation loop
    for _ in range(iterations):
        # Pairwise constraints
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centers[i] - centers[j])
                if radii[i] + radii[j] > d:
                    # Shrink the larger circle proportionally
                    excess = radii[i] + radii[j] - d
                    # Reduce both by half of the excess
                    radii[i] -= excess * 0.5
                    radii[j] -= excess * 0.5
                    radii[i] = max(radii[i], 0)
                    radii[j] = max(radii[j], 0)

        # Re‑enforce border limits
        radii = np.minimum(radii,
                           np.minimum.reduce([centers[:, 0], 1 - centers[:, 0],
                                               centers[:, 1], 1 - centers[:, 1]]))

    return radii


# EVOLVE-BLOCK-END


# ------------------------------------------------------------------
# The following part is unchanged and handles execution & visualization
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


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment to visualize:
    # visualize(centers, radii)