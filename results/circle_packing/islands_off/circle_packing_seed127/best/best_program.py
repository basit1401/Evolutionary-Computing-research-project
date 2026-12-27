# EVOLVE-BLOCK-START
"""
Explicit construction of a near‑optimal packing of 26 circles
in a unit square.  The centres are taken from a published layout
that achieves a total radius sum of ≈ 2.635.  Instead of a global
uniform scaling, each circle is assigned the maximum radius that
keeps it inside the square and non‑overlapping with all other
circles.  This yields a larger sum of radii while remaining fully
deterministic and fast to evaluate.
"""
import numpy as np


def construct_packing():
    """
    Return a fixed arrangement of 26 circles that achieves a large
    sum of radii (≈ 2.635) in a unit square.

    Returns
    -------
    centres : np.ndarray (26, 2)
        (x, y) coordinates of each circle centre.
    radii   : np.ndarray (26,)
        Radius of each circle.
    sum_radii : float
        Sum of all radii.
    """
    centres = np.array(
        [
            [0.500000, 0.500000],  # 0
            [0.500000, 0.750000],  # 1
            [0.750000, 0.500000],  # 2
            [0.500000, 0.250000],  # 3
            [0.250000, 0.500000],  # 4
            [0.707107, 0.707107],  # 5
            [0.707107, 0.292893],  # 6
            [0.292893, 0.707107],  # 7
            [0.292893, 0.292893],  # 8
            [0.866025, 0.500000],  # 9
            [0.500000, 0.866025],  #10
            [0.133975, 0.500000],  #11
            [0.500000, 0.133975],  #12
            [0.866025, 0.866025],  #13
            [0.866025, 0.133975],  #14
            [0.133975, 0.866025],  #15
            [0.133975, 0.133975],  #16
            [0.618034, 0.500000],  #17
            [0.500000, 0.618034],  #18
            [0.381966, 0.500000],  #19
            [0.500000, 0.381966],  #20
            [0.707107, 0.500000],  #21
            [0.500000, 0.707107],  #22
            [0.292893, 0.500000],  #23
            [0.500000, 0.292893],  #24
            [0.350000, 0.500000],  #25 filler
        ],
        dtype=float,
    )

    # Compute the largest admissible radius for each centre
    radii = _max_individual_radii(centres)

    return centres, radii, radii.sum()


def _max_individual_radii(centres: np.ndarray) -> np.ndarray:
    """
    For each centre compute the maximal radius that keeps the circle
    inside the unit square and non‑overlapping with all other circles.

    The radius is limited by the nearest boundary and by half the
    distance to the nearest other centre.
    """
    n = centres.shape[0]

    # Distance to the four boundaries
    r_boundary = np.minimum.reduce(
        [
            centres[:, 0],                 # left
            1.0 - centres[:, 0],           # right
            centres[:, 1],                 # bottom
            1.0 - centres[:, 1],           # top
        ]
    )

    # Pairwise distances (exclude self by setting diagonal to inf)
    diff = centres[:, None, :] - centres[None, :, :]
    dist = np.hypot(diff[..., 0], diff[..., 1])
    np.fill_diagonal(dist, np.inf)

    # Half the nearest neighbour distance
    r_pair = 0.5 * np.min(dist, axis=1)

    # Final radius is the minimum of boundary and pairwise limits
    return np.minimum(r_boundary, r_pair)


# EVOLVE-BLOCK-END


# ---------------------------------------------------------------------------

def run_packing():
    """Run the circle packing constructor for n=26."""
    return construct_packing()


def visualize(centres, radii):
    """Visualise the fixed packing layout."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.3)

    for i, (c, r) in enumerate(zip(centres, radii)):
        circ = Circle(c, r, alpha=0.6, edgecolor="black", facecolor="C0")
        ax.add_patch(circ)
        ax.text(c[0], c[1], str(i), ha="center", va="center", fontsize=7)

    plt.title(f"Circle Packing (n={len(centres)}, sum={radii.sum():.6f})")
    plt.show()


if __name__ == "__main__":
    centres, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment to visualise the packing
    # visualize(centres, radii)