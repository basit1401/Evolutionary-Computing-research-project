# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles with improved radius calculation"""

import numpy as np


def construct_packing():
    """
    Construct a specific arrangement of 26 circles in a unit square
    that attempts to maximize the sum of their radii.
    Returns
    -------
    centers : np.ndarray (26, 2)
        (x, y) coordinates of the circle centres.
    radii   : np.ndarray (26,)
        Radii of the circles.
    sum_radii : float
        Sum of all radii.
    """
    n = 26
    # Hexagonal lattice on a 5×5 grid (spacing 0.2) with two extra circles in the middle row.
    spacing = 0.2
    centers = np.zeros((n, 2))
    idx = 0
    for r in range(5):
        for c in range(5):
            if idx >= n:
                break
            # Offset every other row by half a spacing to create a hexagonal pattern
            x = spacing * (c + 0.5 * (r % 2))
            y = spacing * (r + 0.5 * ((r + 1) % 2))
            centers[idx] = [x, y]
            idx += 1

    # Add two extra circles in the middle row (row index 2)
    if n > 25:
        # centre of the square
        centers[25] = [0.5, 0.5]
        # just below the centre
        centers[24] = [0.5, 0.5 + spacing]

    # Ensure all centres are strictly inside the unit square
    centers = np.clip(centers, 0.0, 1.0)

    radii = _max_radii_from_centres(centers)
    sum_radii = radii.sum()
    return centers, radii, sum_radii


def _max_radii_from_centres(centres):
    """
    Compute the maximum possible radii for each circle position
    such that they don't overlap and stay within the unit square.

    Parameters
    ----------
    centres : np.ndarray (n, 2)

    Returns
    -------
    radii : np.ndarray (n,)
    """
    n = centres.shape[0]

    # Distance to each of the four borders
    left   = centres[:, 0]
    right  = 1.0 - centres[:, 0]
    bottom = centres[:, 1]
    top    = 1.0 - centres[:, 1]
    border_limits = np.minimum(np.minimum(left, right), np.minimum(bottom, top))

    # Pairwise distances between centres
    diff = centres[:, None, :] - centres[None, :, :]
    dists = np.sqrt((diff ** 2).sum(-1))

    # For each circle, the maximum radius is the minimum of
    # 1) distance to a border
    # 2) half the distance to every other centre
    half_dists = dists / 2.0
    # We don't want to consider the zero distance to itself
    np.fill_diagonal(half_dists, np.inf)
    neighbour_limits = half_dists.min(axis=1)

    return np.minimum(border_limits, neighbour_limits)


# EVOLVE-BLOCK-END


def run_packing():
    """Run the circle packing constructor for n=26"""
    return construct_packing()


def visualize(centers, radii):
    """
    Visualise the circle packing.
    """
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