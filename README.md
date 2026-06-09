# croissant-chart

A utility for plotting a probability density function annotated with
quantile information:

- smooth PDF curve,
- dashed vertical lines from the x-axis up to the curve at each
  boundary quantile (by default deciles: 10 %, 20 %, ..., 90 %),
- small dots along the x-axis at the midpoint of each quantile
  (by default 5 %, 15 %, 25 %, ..., 95 %),
- an optional **split mode** that breaks the curve into N closed,
  individually outlined segments — one per quantile band.

The number of bands is controlled by `n_quantiles` (default 10).
Works with any continuous distribution from `scipy.stats`, or any custom
object that exposes `.pdf` and `.ppf`.

![preview](preview.png)

## Installation

```bash
pip install git+https://github.com/racquellevia/croissant-chart.git
```

## Quick example

```python
from croissant_chart import croissant
import matplotlib.pyplot as plt

croissant("norm", loc=0, scale=1, split=True)
plt.show()
```


## Usage

```python
import matplotlib.pyplot as plt
from scipy import stats
from croissant_chart import croissant

# Any of these calling styles work:
croissant(stats.norm(loc=0, scale=1), title="Standard normal")
croissant(stats.norm, loc=0, scale=1)
croissant("norm", loc=0, scale=1)
croissant("gamma", a=2, scale=2, title="Gamma(2, 2)")

plt.show()
```

You can also plot onto an existing `Axes` and customize the styling:

```python
fig, ax = plt.subplots(figsize=(8, 5))
croissant(
    "beta", a=2, b=5,
    ax=ax,
    split=True,                 # maintain segments
    n_quantiles=20,             # 20 segments instead of 10
    curve_color="purple",
    dot_color="orange",
    show_decile_labels=False,
)
```

## API

```python
croissant(
    dist,                 # frozen scipy dist, class, or name
    *,
    x_range=None,         # (lo, hi); defaults driven by tail_quantile
    num_points=1000,
    ax=None,
    curve_color="#2b6cb0", curve_lw=2.0,
    fill=True, fill_alpha=0.15,
    decile_color="#4a5568", decile_linestyle="--",
    decile_lw=1.0, decile_alpha=0.7,
    show_decile_labels=True, decile_label_fontsize=8,
    dot_color="#c53030", dot_size=28.0,
    dot_edgecolor="white", dot_edge_lw=0.6,
    dot_y_offset_pixels=0.0,
    show_y_axis=True, show_top_spine=True, show_right_spine=True,
    split=False, split_gap_pixels=4.0,
    n_quantiles=10, tail_quantile=0.001,
    title=None, xlabel="x", ylabel="Density",
    figsize=(10.0, 6.0),
    **dist_params,
)
```

Returns the matplotlib `Axes` so you can keep customizing.

## License

MIT
