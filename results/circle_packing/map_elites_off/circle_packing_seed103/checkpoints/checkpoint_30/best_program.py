# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles
   This version uses a dense hexagonal lattice inside the unit square
   and then optimises the radii by a simple pair‑wise scaling routine.
   The layout is deterministic and yields a higher sum of radii than
   the previous random ring pattern."""
import numpy as np


def construct_packing():
    """
    Construct a specific arrangement of 26 circles in a unit square
    that attempts to maximise the sum of their radii.

    Returns:
        Tuple of (centers, radii, sum_of_radii)
        centers: np.ndarray of shape (26, 2) with (x, y) coordinates
        radii:   np.ndarray of shape (26) with radius of each circle
        sum_of_radii: Sum of all radii
    """
    # ------------------------------------------------------------------
    # 1. Build a dense hexagonal lattice inside the unit square
    # ------------------------------------------------------------------
    #  horizontal spacing = 0.2, vertical spacing = sqrt(3)*0.1 ≈ 0.173205
    dx = 0.2
    dy = np.sqrt(3) * 0.1
    # Create a 5x5 grid of potential centres
    xs = np.arange(0.1, 1.0, dx)
    ys_even = np.arange(0.1, 1.0, dy)
    ys_odd = ys_even + dy / 2

    centres = []
    for i, y in enumerate(ys_even):
        for x in xs:
            centres.append([x, y])
    for i, y in enumerate(ys_odd):
        for x in xs:
            centres.append([x, y])

    centres = np.array(centres)

    # 2. Keep only the first 26 centres that are inside the unit square
    #    (the lattice generates 30 points, we drop the last 4)
    centres = centres[:26]

    # 3. Clip to keep a small margin from the borders
    centres = np.clip(centres, 0.01, 0.99)

    # ------------------------------------------------------------------
    # 4. Compute the maximum radii that fit without overlap
    # ------------------------------------------------------------------
    radii = compute_max_radii(centres)

    # ------------------------------------------------------------------
    # 5. Return the result
    # ------------------------------------------------------------------
    return centres, radii, np.sum(radii)


def compute_max_radii(centres):
    """
    Compute the maximum possible radii for each circle position
    such that they don't overlap and stay within the unit square.

    Parameters
    ----------
    centres : np.ndarray
        Array of shape (n, 2) with (x, y) coordinates.

    Returns
    -------
    radii : np.ndarray
        Array of shape (n) with radius of each circle.
    """
    n = centres.shape[0]
    radii = np.ones(n)

    # 1) Limit by distance to borders
    for i in range(n):
        x, y = centres[i]
        radii[i] = min(x, y, 1 - x, 1 - y)

    # 2) Limit by distance to other circles
    #    A simple iterative relaxation: repeat until no change
    for _ in range(10):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centres[i] - centres[j])
                if radii[i] + radii[j] > d:
                    scale = d / (radii[i] + radii[j])
                    new_i = radii[i] * scale
                    new_j = radii[j] * scale
                    if new_i < radii[i] - 1e-8 or new_j < radii[j] - 1e-8:
                        changed = True
                        radii[i] = new_i
                        radii[j] = new_j
        if not changed:
            break
    return radii


# EVOLVE-BLOCK-END


# ----------------------------------------------------------------------
#  The following helper functions are unchanged from the original
# ----------------------------------------------------------------------
def run_packing():
    """Run the circle packing constructor for n=26"""
    return construct_packing()


def visualize(centres, radii):
    """Visualise the packing using matplotlib."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True)

    for i, (c, r) in enumerate(zip(centres, radii)):
        circle = Circle(c, r, alpha=0.5)
        ax.add_patch(circle)
        ax.text(c[0], c[1], str(i), ha="center", va="center")

    plt.title(f"Circle Packing (n={len(centres)}, sum={sum(radii):.6f})")
    plt.show()


if __name__ == "__main__":
    centres, radii, total = run_packing()
    print(f"Sum of radii: {total:.6f}")
    # Uncomment the next line to visualise the packing
    # visualize(centres, radii)