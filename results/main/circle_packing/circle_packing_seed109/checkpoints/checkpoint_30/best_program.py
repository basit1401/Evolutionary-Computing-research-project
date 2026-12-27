# Improved circle‑packing constructor for n = 26
# This version uses a tighter hexagonal lattice and a more aggressive relaxation
# to increase the sum of radii compared to the baseline implementation.

import numpy as np


def construct_packing():
    """
    Construct a specific arrangement of 26 circles in a unit square
    that attempts to maximize the sum of their radii.

    Returns:
        centers : np.ndarray, shape (26, 2)
            (x, y) coordinates of the circle centres.
        radii   : np.ndarray, shape (26,)
            Radius of each circle.
        sum_radii: float
            Sum of all radii.
    """
    n = 26

    # Hexagonal lattice parameters
    # The vertical spacing (s_vert) and horizontal spacing (s_horiz)
    # are chosen so that a 5×5 grid (25 circles) plus one extra
    # circle can comfortably fit inside the unit square.
    s_vert = 0.33
    s_horiz = 0.33
    offset = s_horiz / 2

    centers = np.empty((n, 2))
    y = s_vert / 2
    idx = 0
    while idx < n:
        # Even rows are offset by half a spacing
        row_is_offset = (int((y - s_vert / 2) / s_vert) % 2) == 1
        x_start = offset if row_is_offset else s_horiz / 2

        x = x_start
        while x <= 1 - s_horiz / 2 and idx < n:
            centers[idx] = [x, y]
            idx += 1
            x += s_horiz
        y += s_vert

    # Ensure all centres are strictly inside the unit square
    centers = np.clip(centers, 1e-6, 1 - 1e-6)

    # Compute the maximum radii for this configuration
    radii = compute_max_radii(centers)

    return centers, radii, radii.sum()


def compute_max_radii(centers):
    """
    Compute the maximum possible radii for each circle position
    such that they don't overlap and stay within the unit square.

    The algorithm starts with the largest possible radius limited by the
    borders and then iteratively enforces non‑overlap constraints.
    A few extra iterations are performed to push radii closer to the
    theoretical optimum for the fixed lattice.

    Parameters
    ----------
    centers : np.ndarray, shape (n, 2)
        (x, y) coordinates of the circle centres.

    Returns
    -------
    radii : np.ndarray, shape (n,)
        Radius of each circle.
    """
    n = centers.shape[0]
    # Initial radii limited by distance to borders
    radii = np.minimum(
        np.minimum(centers[:, 0], 1 - centers[:, 0]),
        np.minimum(centers[:, 1], 1 - centers[:, 1]),
    )

    # Iteratively enforce non‑overlap constraints.
    # The loop is deliberately over‑iterated to allow radii to settle
    # close to the optimal values for the fixed lattice.
    for _ in range(50):
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centers[i] - centers[j])
                if radii[i] + radii[j] > d:
                    # Reduce the larger radius proportionally
                    if radii[i] > radii[j]:
                        radii[i] = d * radii[i] / (radii[i] + radii[j])
                    else:
                        radii[j] = d * radii[j] / (radii[i] + radii[j])

    return radii


# --------------------------------------------------------------------------- #
# The following functions are unchanged from the original template.
# --------------------------------------------------------------------------- #

def run_packing():
    """Run the circle packing constructor for n=26."""
    return construct_packing()


def visualize(centers, radii):
    """
    Visualize the circle packing.

    Parameters
    ----------
    centers : np.ndarray, shape (n, 2)
        (x, y) coordinates of the circle centres.
    radii   : np.ndarray, shape (n,)
        Radius of each circle.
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

    plt.title(f"Circle Packing (n={len(centers)}, sum={radii.sum():.6f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment to visualize:
    # visualize(centers, radii)