"""Recreate a line-search visualization over a 2D contour landscape.

Run: python line_search_plot.py
Output: line_search_plot.png
"""

import numpy as np
import matplotlib.pyplot as plt


def landscape(x, y):
    """Irregular twin-basin landscape (dark center, bright rim under viridis)."""
    bowl = 0.06 * (x**2 + y**2)
    well_right = 1.2 * np.exp(-((x - 0.9) ** 2 + (y - 0.4) ** 2) / 0.55)
    well_left = 1.0 * np.exp(-((x + 1.3) ** 2 + (y + 0.1) ** 2) / 0.75)
    ridge = 0.25 * np.exp(-((x + 0.1) ** 2 + (y + 0.3) ** 2) / 0.4)
    twist = 0.08 * np.sin(1.2 * x) * np.cos(1.1 * y)
    return bowl - well_right - well_left + ridge + twist


def draw():
    # Grid + contours
    x = np.linspace(-3.3, 3.3, 500)
    y = np.linspace(-2.0, 2.0, 500)
    X, Y = np.meshgrid(x, y)
    Z = landscape(X, Y)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.contour(X, Y, Z, levels=16, cmap="viridis", linewidths=1.6)

    # Optimization trajectory (green star -> magenta square)
    trajectory = np.array(
        [
            [2.75, -1.55],  # start
            [1.90, -0.75],
            [1.35, -0.05],
            [0.80, 0.45],
            [1.15, 0.80],
            [1.05, 0.65],  # end
        ]
    )

    # Search-direction rays with rejected trial points (red X)
    trial_fractions = [1.25, 1.55, 1.90, 2.25]
    for p0, p1 in zip(trajectory[:-1], trajectory[1:]):
        direction = p1 - p0
        ray_end = p0 + direction * 2.6
        ax.plot(
            [p0[0], ray_end[0]],
            [p0[1], ray_end[1]],
            color="#555555",
            linestyle=(0, (6, 4)),
            linewidth=1.1,
            zorder=3,
        )
        for t in trial_fractions:
            trial = p0 + direction * t
            ax.plot(
                trial[0],
                trial[1],
                marker="x",
                color="red",
                markersize=9,
                markeredgewidth=2.2,
                zorder=4,
            )

    # Accepted path (orange)
    ax.plot(
        trajectory[:, 0],
        trajectory[:, 1],
        color="#ff8a1e",
        linewidth=3.2,
        zorder=5,
        solid_capstyle="round",
        solid_joinstyle="round",
    )
    ax.scatter(
        trajectory[1:-1, 0],
        trajectory[1:-1, 1],
        s=55,
        color="#ff8a1e",
        edgecolor="#c96500",
        linewidth=1.2,
        zorder=6,
    )

    # Start marker (green star)
    ax.plot(
        trajectory[0, 0],
        trajectory[0, 1],
        marker="*",
        color="#2ecc40",
        markersize=24,
        markeredgecolor="#0b6623",
        markeredgewidth=1.4,
        zorder=7,
    )

    # End marker (magenta square)
    ax.plot(
        trajectory[-1, 0],
        trajectory[-1, 1],
        marker="s",
        color="#c026d3",
        markersize=15,
        markeredgecolor="#5b0a6b",
        markeredgewidth=1.4,
        zorder=7,
    )

    # Frame styling: thick black border, no ticks
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-1.95, 1.95)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(2.2)
        spine.set_color("black")

    plt.tight_layout()
    plt.savefig("line_search_plot.png", dpi=160, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    draw()
