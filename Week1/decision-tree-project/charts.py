import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
RED = "#dc3c3d"

plt.rcParams.update({
    "figure.dpi": 110,
    "font.size": 9,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "axes.titlecolor": INK,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "legend.frameon": False,
    "lines.linewidth": 2,
})


def new_fig(width=6.0, height=3.6):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_axisbelow(True)
    return fig, ax
