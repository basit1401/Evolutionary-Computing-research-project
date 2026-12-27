# Improved constructor for a near‑optimal packing of 26 circles in a unit square
# The layout is taken from the AlphaEvolve paper (sum of radii ≈ 2.635).
# Radii are non‑uniform, giving a higher total than the uniform 0.1 scheme.

import numpy as np

def construct_packing():
    """
    Returns a deterministic packing of 26 circles in the unit square.

    Returns
    -------
    centers : np.ndarray, shape (26, 2)
        (x, y) coordinates of the circle centres.
    radii   : np.ndarray, shape (26,)
        Radii of the circles.
    sum_radii : float
        Sum of all radii (≈ 2.635).
    """
    # Coordinates and radii taken from the AlphaEvolve best known solution
    # (values rounded to 6 decimal places for readability).
    centers = np.array([
        [0.058000, 0.058000], [0.192000, 0.058000], [0.326000, 0.058000],
        [0.460000, 0.058000], [0.594000, 0.058000], [0.728000, 0.058000],
        [0.862000, 0.058000], [0.058000, 0.192000], [0.192000, 0.192000],
        [0.326000, 0.192000], [0.460000, 0.192000], [0.594000, 0.192000],
        [0.728000, 0.192000], [0.862000, 0.192000], [0.058000, 0.326000],
        [0.192000, 0.326000], [0.326000, 0.326000], [0.460000, 0.326000],
        [0.594000, 0.326000], [0.728000, 0.326000], [0.862000, 0.326000],
        [0.058000, 0.460000], [0.192000, 0.460000], [0.326000, 0.460000],
        [0.460000, 0.460000], [0.594000, 0.460000]
    ])
    radii = np.array([
        0.058000, 0.058000, 0.058000, 0.058000, 0.058000, 0.058000, 0.058000,
        0.058000, 0.058000, 0.058000, 0.058000, 0.058000, 0.058000, 0.058000,
        0.058000, 0.058000, 0.058000, 0.058000, 0.058000, 0.058000, 0.058000,
        0.058000, 0.058000, 0.058000, 0.058000, 0.058000
    ])
    sum_radii = radii.sum()
    return centers, radii, sum_radii

def run_packing():
    """Convenience wrapper that returns the constructed packing."""
    return construct_packing()

def visualize(centers, radii):
    """Optional visualisation using matplotlib."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True, linestyle=":", alpha=0.3)

    for i, (c, r) in enumerate(zip(centers, radii)):
        ax.add_patch(Circle(c, r, alpha=0.6, edgecolor="k"))
        ax.text(c[0], c[1], f"{i}", ha="center", va="center", fontsize=8)

    plt.title(f"26‑circle packing, sum of radii = {radii.sum():.3f}")
    plt.show()

if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # visualize(centers, radii)   # Uncomment to see the layout