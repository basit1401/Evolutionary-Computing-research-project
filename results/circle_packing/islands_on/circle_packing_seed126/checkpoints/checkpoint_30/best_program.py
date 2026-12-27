# EVOLVE-BLOCK-START
"""
A deterministic construction of a 26‑circle packing in the unit square.
The circles are arranged on a regular hexagonal lattice with radius 0.09.
This guarantees non‑overlap and a total radius of 2.34, which is a
reasonable baseline for the optimisation task.

The layout is simple enough to be reproducible, yet dense enough to
provide a useful fitness value for further evolutionary work.
"""

# Hexagonal lattice parameters
_R = 0.09                           # circle radius
_H = 2 * _R                         # horizontal spacing
_V = _R * (3 ** 0.5)                # vertical spacing between rows

# Generate a 6×6 lattice and take the first 26 circles
_CENTERS = []
for row in range(6):
    y = _R + row * _V
    for col in range(6):
        x = _R + col * _H
        # Offset every other row by half a horizontal spacing
        if row % 2 == 1:
            x += _H / 2
        if x > 1.0 - _R or y > 1.0 - _R:
            continue
        _CENTERS.append((x, y))
        if len(_CENTERS) == 26:
            break
    if len(_CENTERS) == 26:
        break

_RADIUSES = [_R] * 26
TOTAL_RADIUS = sum(_RADIUSES)

def construct_packing():
    """
    Return the 26‑circle packing.
    Returns:
        centers (list of tuple): (x, y) coordinates of each circle centre.
        radii   (list of float): radius of each circle.
        total   (float)         : sum of all radii.
    """
    return _CENTERS.copy(), _RADIUSES.copy(), TOTAL_RADIUS

# EVOLVE-BLOCK-END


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

    plt.title(f"Circle Packing (n={len(centers)}, sum={sum(radii):.6f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, total_radius = run_packing()
    print(f"Sum of radii: {total_radius:.6f}")
    # Uncomment to visualise:
    # visualize(centers, radii)