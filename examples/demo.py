"""Render a 2x2 grid of split-mode example plots."""
import matplotlib.pyplot as plt
from croissant_chart import croissant

CURVE = "#2b6cb0"


def style(ax, **kwargs):
    croissant(
        ax=ax,
        split=True,
        show_decile_labels=False,
        dot_color=CURVE,
        dot_y_offset_pixels=10,
        show_y_axis=False,
        show_top_spine=False,
        show_right_spine=False,
        ylabel="",
        **kwargs,
    )


def main():
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    style(axes[0, 0], dist="norm",  loc=0, scale=1, title="Normal(0, 1)")
    style(axes[0, 1], dist="gamma", a=2, scale=2, title="Gamma(a=2, scale=2)")
    style(axes[1, 0], dist="beta",  a=2, b=5,     title="Beta(2, 5)")
    style(axes[1, 1], dist="t",     df=4, loc=0, scale=1, title="Student-t (df=4)")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
