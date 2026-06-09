"""Core plotting routine."""
from __future__ import annotations

from typing import Optional, Tuple, Any

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
from matplotlib.patches import Polygon
from matplotlib.colors import to_rgba
from scipy import stats


def _resolve_distribution(dist: Any, **params) -> Any:
    """Accept either a frozen scipy.stats distribution, a distribution class,
    or the name of one (e.g. 'norm', 'gamma'), and return a frozen instance.
    """
    # Already frozen (has both .pdf and .ppf as bound methods on an instance
    # that doesn't take shape args)
    if hasattr(dist, "pdf") and hasattr(dist, "ppf") and not isinstance(dist, str):
        # Heuristic: a frozen dist is a rv_frozen; a dist class would need params
        if dist.__class__.__name__ == "rv_frozen":
            if params:
                raise ValueError(
                    "Distribution is already frozen; do not also pass params."
                )
            return dist
        # It's a distribution class like scipy.stats.norm
        return dist(**params)

    if isinstance(dist, str):
        if not hasattr(stats, dist):
            raise ValueError(f"Unknown scipy.stats distribution: {dist!r}")
        return getattr(stats, dist)(**params)

    raise TypeError(
        "dist must be a frozen scipy.stats distribution, a distribution class, "
        "or the name of one as a string."
    )


def croissant(
    dist: Any,
    *,
    x_range: Optional[Tuple[float, float]] = None,
    num_points: int = 1000,
    ax: Optional[plt.Axes] = None,
    curve_color: str = "#2b6cb0",
    curve_lw: float = 2.0,
    fill: bool = True,
    fill_alpha: float = 0.15,
    decile_color: str = "#4a5568",
    decile_linestyle: str = "--",
    decile_lw: float = 1.0,
    decile_alpha: float = 0.7,
    show_decile_labels: bool = True,
    decile_label_fontsize: int = 8,
    dot_color: str = "#2b6cb0",
    dot_size: float = 28.0,
    dot_edgecolor: str = "white",
    dot_edge_lw: float = 0.6,
    dot_y_offset_pixels: float = 10.0,
    show_y_axis: bool = True,
    show_top_spine: bool = True,
    show_right_spine: bool = True,
    split: bool = False,
    split_gap_pixels: float = 4.0,
    n_quantiles: int = 10,
    tail_quantile: float = 0.001,
    title: Optional[str] = None,
    xlabel: str = "x",
    ylabel: str = "Density",
    figsize: Tuple[float, float] = (10.0, 6.0),
    **dist_params,
) -> plt.Axes:
    """Plot a probability density function with quantile markers.

    The plot includes:

    * the smooth PDF curve (optionally shaded),
    * dashed vertical lines from the x-axis up to the curve at each
      boundary quantile (by default the deciles: 10 %, 20 %, ..., 90 %),
    * small dots along the x-axis at the midpoint of each band
      (by default 5 %, 15 %, 25 %, ..., 95 %).

    The number of bands is controlled by ``n_quantiles`` (default 10).

    Parameters
    ----------
    dist : scipy.stats frozen distribution, distribution class, or str
        Examples that all work the same way::

            from scipy import stats
            croissant(stats.norm(loc=0, scale=1))
            croissant(stats.norm, loc=0, scale=1)
            croissant("norm", loc=0, scale=1)
            croissant("gamma", a=2, scale=2)

    x_range : (float, float), optional
        x-axis limits. When not given, defaults to ``(ppf(tail_quantile),
        ppf(1 - tail_quantile))`` plus a 5 % pad on each side. Pass a value
        explicitly to override the tail behavior entirely.
    num_points : int
        Number of points used to evaluate the PDF.
    ax : matplotlib Axes, optional
        Axes to draw on. A new figure is created if not provided.
    curve_color, curve_lw, fill, fill_alpha
        Styling for the PDF curve and its fill.
    decile_color, decile_linestyle, decile_lw, decile_alpha
        Styling for the decile vertical lines.
    show_decile_labels, decile_label_fontsize
        Whether to label each decile line ("10%", "20%", ...) above its top.
    dot_color, dot_size, dot_edgecolor, dot_edge_lw
        Styling for the midpoint-quantile dots on the x-axis.
    dot_y_offset_pixels : float
        Raise the dots this many display pixels above the x-axis (y = 0).
        The offset is applied in screen space, so it stays constant when
        the figure is resized. Defaults to 0 (dots sit on the axis).
    show_y_axis : bool
        If False, hides the y-axis spine, ticks, tick labels, and label.
    show_top_spine, show_right_spine : bool
        Toggle the top and right border lines of the plot frame.
    split : bool
        If True, draw the curve as 10 independent closed segments separated
        by a small gap at each decile. Each segment is fully outlined in
        ``curve_color`` (curve along the top, vertical edges at the band
        boundaries, baseline along the bottom). The decile dashed lines
        are suppressed automatically. Default False.
    split_gap_pixels : float
        Width of the gap between segments when ``split=True``, in display
        pixels. Default 4.
    n_quantiles : int
        Number of equal-probability bands to divide the distribution into.
        Default 10 (deciles). The plot will have ``n_quantiles - 1``
        boundary vertical lines and ``n_quantiles`` midpoint dots on the
        x-axis. In split mode, the curve is broken into this many segments.
        Must be >= 2.
    tail_quantile : float
        Probability mass left outside each tail when ``x_range`` is at its
        default. The default x-range is ``(ppf(tail_quantile),
        ppf(1 - tail_quantile))`` plus 5 % padding. Default 0.001, so the
        curve extends to roughly the 0.1 % and 99.9 % quantiles. Lower
        values push the cutoff further into the tails (the PDF is closer
        to zero at the chart edge); higher values bring it in. Must lie
        in the open interval (0, 0.5). Ignored when ``x_range`` is given
        explicitly.
    title, xlabel, ylabel, figsize
        Standard plot annotations / sizing.
    **dist_params
        Extra keyword arguments forwarded when ``dist`` is a class or string.

    Returns
    -------
    matplotlib.axes.Axes
        The axes containing the plot.
    """
    frozen = _resolve_distribution(dist, **dist_params)

    if n_quantiles < 2:
        raise ValueError(
            f"n_quantiles must be >= 2 (got {n_quantiles}); fewer than two "
            "bands would leave no quantile boundaries to plot."
        )

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    # Choose an x-range that covers nearly the whole distribution.
    if x_range is None:
        if not (0.0 < tail_quantile < 0.5):
            raise ValueError(
                f"tail_quantile must be in (0, 0.5); got {tail_quantile!r}."
            )
        lo = float(frozen.ppf(tail_quantile))
        hi = float(frozen.ppf(1.0 - tail_quantile))
        if not (np.isfinite(lo) and np.isfinite(hi)):
            raise ValueError(
                "Could not determine a finite x-range from the distribution; "
                "pass x_range=(lo, hi) explicitly."
            )
        pad = (hi - lo) * 0.05
        x_range = (lo - pad, hi + pad)

    x = np.linspace(x_range[0], x_range[1], num_points)
    y = frozen.pdf(x)

    # Boundary quantile x-positions (i/N for i in 1..N-1) — needed early so
    # that split mode can use them as segment boundaries. With n_quantiles=10
    # these are the deciles (10%, 20%, ..., 90%).
    boundary_qs = [i / n_quantiles for i in range(1, n_quantiles)]
    boundary_xs = [float(frozen.ppf(q)) for q in boundary_qs]
    boundary_ys = [float(frozen.pdf(xq)) for xq in boundary_xs]

    # Set xlim now so ax.transData reflects the final data->display mapping
    # before we use it to convert the split gap from pixels to data units.
    ax.set_xlim(x_range)

    if not split:
        # Single continuous curve.
        ax.plot(x, y, color=curve_color, linewidth=curve_lw, zorder=3)
        if fill:
            ax.fill_between(x, 0, y, color=curve_color, alpha=fill_alpha, zorder=1)
    else:
        # n_quantiles segments, separated by a `split_gap_pixels` gap at each
        # boundary. Each segment is a fully closed polygon: vertical edges
        # at its left and right boundaries, the PDF curve along the top,
        # and the baseline along the bottom — all outlined in `curve_color`.
        inv = ax.transData.inverted()
        x_left_data = inv.transform((0.0, 0.0))[0]
        x_right_data = inv.transform((split_gap_pixels, 0.0))[0]
        half_gap = (x_right_data - x_left_data) / 2.0

        # Edges of the bands: [xmin, q1, q2, ..., q_{N-1}, xmax].
        edges = [x_range[0]] + boundary_xs + [x_range[1]]
        total_width = x_range[1] - x_range[0]

        face_color = to_rgba(curve_color, fill_alpha) if fill else "none"

        for i in range(n_quantiles):
            seg_lo = edges[i] + (half_gap if i > 0 else 0.0)
            seg_hi = edges[i + 1] - (half_gap if i < n_quantiles - 1 else 0.0)
            if seg_hi <= seg_lo:
                continue
            n = max(int(num_points * (seg_hi - seg_lo) / total_width), 8)
            xs = np.linspace(seg_lo, seg_hi, n)
            ys = frozen.pdf(xs)
            # Polygon path: bottom-left → up the left edge (implicit via
            # first curve point at xs[0]=seg_lo) → curve across → down the
            # right edge → closed=True walks the baseline back to start.
            verts = [(seg_lo, 0.0)]
            verts.extend(zip(xs, ys))
            verts.append((seg_hi, 0.0))
            poly = Polygon(
                verts,
                closed=True,
                facecolor=face_color,
                edgecolor=curve_color,
                linewidth=curve_lw,
                joinstyle="miter",
                zorder=3,
            )
            ax.add_patch(poly)

    # Decile vertical lines (10%, 20%, ..., 90%) — only when NOT splitting.
    # Boundary vertical lines (at each q_i for i in 1..N-1) — only when NOT splitting.
    if not split:
        for q, xq, yq in zip(boundary_qs, boundary_xs, boundary_ys):
            ax.vlines(
                xq, 0, yq,
                colors=decile_color,
                linestyles=decile_linestyle,
                linewidth=decile_lw,
                alpha=decile_alpha,
                zorder=2,
            )
            if show_decile_labels:
                ax.text(
                    xq, yq, f"{int(round(q * 100))}%",
                    ha="center", va="bottom",
                    fontsize=decile_label_fontsize,
                    color=decile_color,
                )

    # Midpoint-quantile dots on the x-axis: at ((i + 0.5) / N) for i in 0..N-1.
    # With n_quantiles=10 these are at 5%, 15%, 25%, ..., 95%.
    midpoint_qs = [(i + 0.5) / n_quantiles for i in range(n_quantiles)]
    midpoint_xs = [float(frozen.ppf(q)) for q in midpoint_qs]

    if dot_y_offset_pixels:
        dot_transform = mtransforms.offset_copy(
            ax.transData, fig=ax.figure, y=dot_y_offset_pixels, units="dots"
        )
    else:
        dot_transform = ax.transData

    ax.scatter(
        midpoint_xs,
        np.zeros(len(midpoint_xs)),
        s=dot_size,
        color=dot_color,
        edgecolors=dot_edgecolor,
        linewidths=dot_edge_lw,
        zorder=5,
        clip_on=False,
        transform=dot_transform,
    )

    ax.set_xlim(x_range)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)

    if not show_y_axis:
        ax.yaxis.set_visible(False)
        ax.spines["left"].set_visible(False)
    if not show_top_spine:
        ax.spines["top"].set_visible(False)
    if not show_right_spine:
        ax.spines["right"].set_visible(False)

    return ax
