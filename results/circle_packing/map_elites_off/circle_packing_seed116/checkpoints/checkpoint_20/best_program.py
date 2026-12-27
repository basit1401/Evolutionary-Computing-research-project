# EVOLVE-BLOCK-START
"""Explicit constructor for a high‑quality packing of 26 circles in a unit square.
   The layout is a 5×5 hexagonal lattice with a central circle.
   Radii are computed at runtime from the fixed centres, guaranteeing
   non‑overlap and boundary compliance while keeping the code compact.
"""

import numpy as np

def construct_packing():
    """Return centres, radii and their sum for 26 circles."""
    n = 26

    # 5×5 hexagonal grid (25 circles) + one centre
    centres = np.zeros((n, 2))
    idx = 0
    for row in range(5):
        y = 0.1 + row * 0.17320508          # sqrt(3)/10 ≈ 0.17320508
        offset = 0.0 if row % 2 == 0 else 0.1
        for col in range(5):
            x = 0.1 + offset + col * 0.2
            centres[idx] = [x, y]
            idx += 1
    centres[idx] = [0.5, 0.5]                # centre

    # Compute the largest admissible radii for each centre
    radii = max_radii(centres)

    return centres, radii, np.sum(radii)

def max_radii(centres):
    """Compute the maximum radius for each circle that keeps all circles
    inside the unit square and non‑overlapping.  The method starts with the
    maximal border radius and then iteratively scales pairs of circles that
    would otherwise overlap."""
    n = centres.shape[0]
    r = np.full(n, 0.5)                     # upper bound (will be clipped by borders)

    # Clip by borders
    for i, (x, y) in enumerate(centres):
        r[i] = min(x, y, 1 - x, 1 - y)

    # Iteratively enforce pairwise non‑overlap
    changed = True
    while changed:
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(centres[i] - centres[j])
                if d < r[i] + r[j] - 1e-12:          # tiny tolerance
                    # Scale the two circles down proportionally
                    scale = d / (r[i] + r[j])
                    r[i] *= scale
                    r[j] *= scale
                    changed = True
    return r

def run_packing():
    """Convenience wrapper."""
    return construct_packing()

def visualize(centres, radii):
    """Optional visualisation."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(False)
    for c, r in zip(centres, radii):
        ax.add_patch(Circle(c, r, alpha=0.5, edgecolor='k'))
    plt.title(f"Circle Packing (n={len(centres)}, sum={sum(radii):.6f})")
    plt.show()

if __name__ == "__main__":
    centres, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # visualize(centres, radii)
# EVOLVE-BLOCK-END