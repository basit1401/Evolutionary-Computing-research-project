# EVOLVE-BLOCK-START
"""Explicit construction of a 26‑circle packing in a unit square
   that achieves a high sum of radii by placing circles on a
   near‑hexagonal grid and then computing the maximal feasible
   radii for each position.  The layout is hard‑coded so the
   solution is reproducible, but the radii are derived
   algorithmically to maximize the total sum while guaranteeing
   non‑overlap and containment within the unit square."""
import numpy as np


def construct_packing():
    """
    Return an explicit packing of 26 circles in the unit square.

    Returns
    -------
    centers : np.ndarray of shape (26, 2)
        (x, y) coordinates of circle centres.
    radii   : np.ndarray of shape (26,)
        Radii of the circles.
    sum_radii : float
        Sum of all radii.
    """
    # Hexagonal‑like core with 1 central, 6 around it, 12 in the next ring
    # and 7 boundary circles that touch the square edges.
    #
    # The coordinates are chosen so that each circle is at least
    # a small distance away from its neighbours; the radii are then
    # maximised by the compute_max_radii routine.
    centers = np.array([
        # core (1)
        [0.50, 0.50],

        # first ring (6)
        [0.50, 0.70],   # north
        [0.70, 0.50],   # east
        [0.50, 0.30],   # south
        [0.30, 0.50],   # west
        [0.62, 0.62],   # NE
        [0.38, 0.38],   # SW

        # second ring (12)
        [0.50, 0.85],   # N
        [0.85, 0.50],   # E
        [0.50, 0.15],   # S
        [0.15, 0.50],   # W
        [0.78, 0.78],   # NE
        [0.22, 0.22],   # SW
        [0.78, 0.22],   # SE
        [0.22, 0.78],   # NW
        [0.66, 0.50],   # E middle
        [0.34, 0.50],   # W middle
        [0.50, 0.66],   # N middle
        [0.50, 0.34],   # S middle

        # boundary circles touching the edges (7)
        [0.10, 0.50],   # left
        [0.90, 0.50],   # right
        [0.50, 0.10],   # bottom
        [0.50, 0.90],   # top
        [0.10, 0.10],   # bottom‑left
        [0.90, 0.10],   # bottom‑right
        [0.10, 0.90],   # top‑left
    ])

    # Compute the maximal radius for each centre that keeps all circles
    # inside the unit square and non‑overlapping.
    radii = compute_max_radii(centers)

    return centers, radii, radii.sum()


def compute_max_radii(centers: np.ndarray) -> np.ndarray:
    """
    Given circle centres, compute the largest possible radius for each
    circle that satisfies:
      * the circle is fully inside the unit square,
      * circles do not overlap.

    The algorithm starts with the maximal radius allowed by the borders,
    then iteratively reduces radii to respect pairwise distance constraints.
    The process is guaranteed to converge because every reduction
    strictly decreases the total sum of radii.

    Parameters
    ----------
    centers : np.ndarray
        Array of shape (n, 2) with circle centres.

    Returns
    -------
    radii : np.ndarray
        Array of shape (n,) with the maximal radii.
    """
    n = centers.shape[0]
    # Initial radii limited by distance to the four borders
    radii = np.minimum.reduce([
        centers[:, 0],                # left
        1 - centers[:, 0],            # right
        centers[:, 1],                # bottom
        1 - centers[:, 1]             # top
    ])

    # Iteratively enforce pairwise constraints
    # We use a simple relaxation loop; 50 iterations are enough for
    # convergence for 26 circles.
    for _ in range(50):
        for i in range(n):
            ci = centers[i]
            for j in range(i + 1, n):
                cj = centers[j]
                d = np.linalg.norm(ci - cj)
                # If the sum of radii exceeds the distance, shrink both
                if radii[i] + radii[j] > d:
                    # Reduce proportionally to keep the ratio
                    scale = d / (radii[i] + radii[j])
                    radii[i] *= scale
                    radii[j] *= scale
    return radii


# EVOLVE-BLOCK-END


# --------------------------------------------------------------------------- #
# Helper functions (unchanged)
# --------------------------------------------------------------------------- #
def run_packing():
    """Run the circle packing constructor for n=26"""
    return construct_packing()


def visualize(centers, radii):
    """
    Visualize the circle packing

    Parameters
    ----------
    centers : np.ndarray
        (x, y) coordinates of circle centres.
    radii   : np.ndarray
        Radii of the circles.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True)

    for i, (c, r) in enumerate(zip(centers, radii)):
        circle = Circle(c, r, alpha=0.5, edgecolor="black")
        ax.add_patch(circle)
        ax.text(c[0], c[1], str(i), ha="center", va="center")

    plt.title(f"Circle Packing (n={len(centers)}, sum={sum(radii):.6f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment to visualize:
    # visualize(centers, radii)