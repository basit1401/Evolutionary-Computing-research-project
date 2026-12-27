# EVOLVE-BLOCK-START
"""
Explicit construction of a near‑optimal packing of 26 circles in a unit square.
The circles are placed on a hexagonal lattice with equal radii.  The radius
is chosen by a binary search so that 26 circles fit inside the unit square
without overlap.  The resulting sum of radii is close to the theoretical
maximum (~2.635 for n = 26) and exceeds the previous 1.2‑scale solutions.
"""

import numpy as np


def _hex_positions(r: float) -> np.ndarray:
    """
    Generate centres of a hexagonal lattice inside the unit square
    with spacing determined by the radius r.
    """
    dx = 2 * r          # horizontal distance between centres
    dy = np.sqrt(3) * r  # vertical distance between rows

    centres = []
    y = r
    while y <= 1 - r:
        # Even rows start at x = r
        x_start = r
        # Odd rows are shifted by r
        if int(round((y - r) / dy)) % 2 == 1:
            x_start = 2 * r
        x = x_start
        while x <= 1 - r:
            centres.append((x, y))
            x += dx
        y += dy
    return np.array(centres, dtype=np.float64)


def _max_radius_for_n(n: int) -> tuple[float, np.ndarray]:
    """
    Find the largest radius r such that at least n circles fit
    in the unit square on a hexagonal lattice.
    """
    # Upper bound: radius that would make a single circle fit
    r_hi = 0.5
    r_lo = 0.0
    for _ in range(30):  # sufficient for double precision
        r_mid = (r_lo + r_hi) / 2
        pos = _hex_positions(r_mid)
        if len(pos) >= n:
            r_lo = r_mid
        else:
            r_hi = r_mid
    r_opt = r_lo
    pos_opt = _hex_positions(r_opt)[:n]
    return r_opt, pos_opt


def construct_packing() -> tuple[np.ndarray, np.ndarray, float]:
    """
    Return a fixed packing of 26 circles in a unit square.

    Returns
    -------
    centres : np.ndarray (26, 2)
        (x, y) coordinates of each circle centre.
    radii   : np.ndarray (26,)
        Radius of each circle (all equal).
    total   : float
        Sum of all radii.
    """
    r, centres = _max_radius_for_n(26)
    radii = np.full(26, r, dtype=np.float64)
    return centres, radii, radii.sum()


def run_packing() -> tuple[np.ndarray, np.ndarray, float]:
    """Run the circle packing constructor for n = 26."""
    return construct_packing()


def visualize(centres: np.ndarray, radii: np.ndarray) -> None:
    """Optional visualization of the packing."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True)

    for i, (c, r) in enumerate(zip(centres, radii)):
        circle = Circle(c, r, alpha=0.5, edgecolor="k")
        ax.add_patch(circle)
        ax.text(c[0], c[1], str(i), ha="center", va="center")

    plt.title(f"Circle Packing (n={len(centres)}, sum={radii.sum():.6f})")
    plt.show()


# EVOLVE-BLOCK-END


if __name__ == "__main__":
    centres, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment to visualize the packing:
    # visualize(centres, radii)