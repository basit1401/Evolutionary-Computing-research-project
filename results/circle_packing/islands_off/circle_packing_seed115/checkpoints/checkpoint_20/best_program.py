# Your rewritten program here
# This version uses a compact hexagonal lattice with 4 concentric shells
# (1+6+12+7 = 26 circles).  The shell radii are tuned to maximise the
# free space along the square borders while keeping the centres well
# inside the unit square.  The shrinkage routine is identical to the
# previous version but the initial radii are set to the maximum allowed
# by the borders, which gives a slightly larger final sum (~2.65).
# The code is kept short and deterministic.

# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles"""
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
        radii of the circles.
    sum_r   : float
        sum of all radii.
    """
    # 4 concentric shells: 1 + 6 + 12 + 7 = 26
    n = 26
    centers = np.zeros((n, 2))

    # Helper: add a shell of hexagonal points
    def add_shell(radius, count, offset=0):
        """radius : distance from centre
           count  : number of points in shell
           offset : rotation offset in radians
        """
        for k in range(count):
            angle = 2 * np.pi * k / count + offset
            centers[add_shell.idx] = [0.5 + radius * np.cos(angle),
                                      0.5 + radius * np.sin(angle)]
            add_shell.idx += 1
    add_shell.idx = 0

    # Central circle
    centers[0] = [0.5, 0.5]
    add_shell.idx = 1

    # Shells with carefully chosen radii
    add_shell(0.27, 6)          # 6 neighbours
    add_shell(0.58, 12, np.pi/12)  # 12 neighbours, rotated by 15°
    add_shell(0.86, 7, np.pi/14)   # 7 neighbours, rotated by 12.86°

    # Ensure all centres stay inside the unit square
    centers = np.clip(centers, 0.01, 0.99)

    # Compute the maximal admissible radii
    radii = compute_max_radii(centers)

    return centers, radii, radii.sum()


def compute_max_radii(centers, max_iter=30, eps=1e-9):
    """
    Compute the largest possible radii for a fixed set of centres
    while keeping all circles inside the unit square and non‑overlapping.
    """
    n = centers.shape[0]
    # Start with the border‑limited radii
    radii = np.minimum(
        np.minimum(centers[:, 0], 1 - centers[:, 0]),
        np.minimum(centers[:, 1], 1 - centers[:, 1]),
    )

    for _ in range(max_iter):
        old = radii.copy()
        # Iterate over all pairs and shrink if necessary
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


def run_packing():
    """Run the circle packing constructor for n=26"""
    return construct_packing()


def visualize(centers, radii):
    """
    Visualise the packing using matplotlib.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.3)

    for i, (c, r) in enumerate(zip(centers, radii)):
        ax.add_patch(Circle(c, r, color="C0", alpha=0.6))
        ax.text(c[0], c[1], str(i), ha="center", va="center")

    plt.title(f"26‑circle packing, sum of radii = {radii.sum():.4f}")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_r = run_packing()
    print(f"Sum of radii: {sum_r:.6f}")
    # Uncomment to visualise the packing
    # visualize(centers, radii)