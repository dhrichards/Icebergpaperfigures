"""Rebuild the main and appendix calving figures with NumPy, pandas and Matplotlib.

Run python plot_calving.py [calving_plot_data.csv] from the output directory.
Use extract_calving.py to generate the CSV from final checkpoints. A larger
results table with the same columns is also accepted. Profiles use the
rightmost surface crossing even when the fine mesh remains connected at
the base. Thus D_s / t_fail is a surface-distance estimate.
"""
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter
import numpy as np
import pandas as pd

HEIGHTS = (400, 450, 500, 550)
RATE_UNIT = "year"
NORMALISE_DISTANCE = True  # Set False to show D_s in metres in panel (c).
# Length (m), tensile strength (kPa), cellfactor, marker, line style, size (pt).
SERIES = [
    (5,   100,   1, "s", "-",  6.5),
    (5,   100,   2, "x", (0,(5,1.8,1,1.8,1,1.8)), 5.7),
    (2.5, 100,   1, "o", "--", 5.1),
    (5,   70.71, 1, "D", "-.", 5.0),
    (5,   70.71, 2, "^", ":", 5.8),
]


def select_runs(df):
    """Use one event per thickness, material and mesh at the reference timestep."""
    good = (
        df.H.isin(HEIGHTS) & (df.n == 3)
        & (((df.l == 5) & df.sigmac.isin([70.71,100]) & df.cellfactor.isin([1,2]))
           | ((df.l == 2.5) & (df.sigmac == 100) & (df.cellfactor == 1)))
        & (df.L == 10) & (df.dtstar == 2) & (df["T"] == 10)
        & (df.level == 0) & (df.threshold == 0.5)
        & df.folder.str.endswith(("_T10__end.bp", "_T10_smallstart_end.bp"), na=False)
        & (df.status == "ok") & (df.surface_status == "ok")
        # The refined series tests surface distance even when the front remains connected.
        & ((df.cellfactor == 2) | df.separation_detected.astype(str).str.lower().isin(["true", "1", "1.0"]))
        & (df.surface_distance_m > 0) & (df.t_fail_days > 0)
        & np.isfinite(df.surface_distance_m) & np.isfinite(df.t_fail_days)
    )
    if "first_dtstar" in df:
        good &= df.first_dtstar.isna() | np.isclose(df.first_dtstar, .01)
    out = df[good].copy()
    out["rate"] = out.surface_distance_m / out.t_fail_days
    out["distance_ratio"] = out.surface_distance_m / out.H
    keys = ["l", "sigmac", "cellfactor", "H"]
    if out.duplicated(keys).any():
        raise ValueError("Multiple events share a fit point. Check the input selection.")
    return out.sort_values("H")


def power_law(heights, y):
    """Fit y = y500 * (H / 500 m)**p by least squares in log space."""
    p, log_y500 = np.polyfit(np.log(heights / 500.0), np.log(y), 1)
    return p, np.exp(log_y500)


STYLE = {
    "font.family": "cmr10", "axes.formatter.use_mathtext": True,
    "mathtext.fontset": "cm", "pdf.fonttype": 42, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.labelpad": 3.2,
    "axes.linewidth": .60, "axes.edgecolor": "0.25",
    "xtick.major.width": .6, "ytick.major.width": .6,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "xtick.major.size": 3, "ytick.major.size": 3,
}


def plot_calving(data, appendix, normalise=NORMALISE_DISTANCE, rate_unit=RATE_UNIT):
    # Fixed length scale in the appendix and fixed mesh ratio in the main figure.
    if appendix:
        series = [v for v in SERIES if v[0] == 5]
    else:
        series = [v for v in SERIES if v[2] == 1]
    if rate_unit == "year":
        days_per_unit = 365.25
        rate_label = r"$D_s/t_{\mathrm{fail}}$ (m yr$^{-1}$)"
        rate_range, rate_ticks = (14.5, 340.), [20, 30, 50, 100, 200, 300]
    elif rate_unit == "day":
        days_per_unit = 1.
        rate_label = r"$D_s/t_{\mathrm{fail}}$ (m day$^{-1}$)"
        rate_range, rate_ticks = (.04, .95), [.05, .1, .2, .3, .5, .8]
    else:
        raise ValueError('Choose "day" or "year" as the rate unit.')
    if normalise:
        distance_key = "distance_ratio"
        distance_label = r"$D_s/H$"
        distance_range = (.046, .225)
        distance_ticks = [.05, .07, .10, .15, .20]
    else:
        distance_key = "surface_distance_m"
        distance_label = r"$D_s$ (m)"
        distance_range = (25, 95)
        distance_ticks = [30, 40, 60, 80]

    panels = [
        ("rate", "(a)  Calving rate", rate_label, rate_range, rate_ticks),
        ("t_fail_days", "(b)  Failure time", r"$t_{\mathrm{fail}}$ (days)",
         (30, 2100), [50, 100, 200, 500, 1000, 2000]),
        (distance_key, "(c)  Surface distance", distance_label,
         distance_range, distance_ticks),
    ]
    estimates = []
    with plt.rc_context(STYLE):
        # Full Copernicus text width. Save without tight bounding-box cropping.
        height = 129 + 6 * (len(series) - 3)
        fig = plt.figure(figsize=(177 / 25.4, height / 25.4))
        grid = fig.add_gridspec(2, 2, left=.106, right=.977, bottom=(.105*129)/height, top=(.682*129)/height,
                                width_ratios=(1.30, 1), wspace=.37, hspace=.51)
        rate_ax = fig.add_subplot(grid[:, 0])
        time_ax = fig.add_subplot(grid[0, 1], sharex=rate_ax)
        distance_ax = fig.add_subplot(grid[1, 1], sharex=rate_ax)
        axes = (rate_ax, time_ax, distance_ax)
        extra = height-129
        key = fig.add_axes([.033, (.755*129)/height, .939, (.238*129+extra)/height])
        key.set(xlim=(0, 1), ylim=(-extra/(.238*129), 1))
        key.set_axis_off()
        cols = [.121, .226, .365, .495, .61, .757, .92]
        header = [r"$\ell$ (m)", r"$\sigma_t$ (kPa)", r"$K_{\mathrm{IC}}$ (kPa m$^{1/2}$)",
                  r"$h/\ell$", "(a) Rate", "(b) Time", r"(c) $D_s/H$" if normalise else r"(c) $D_s$"]
        key.text(.753, .91, r"Power-law exponent, $p$", ha="center", va="center", fontsize=9)
        key.hlines(.805, .549, .997, color=".67", lw=.55)
        for x, name in zip(cols, header):
            key.text(x, .705, name, ha="center", va="center", fontsize=8.8)
        key.hlines(.603, 0, 1, color=".69", lw=.60)

        for ax, (_, title, label, limits, ticks) in zip(axes, panels):
            ax.set(xscale="log", yscale="log", xlim=(393, 559), ylim=limits,
                   ylabel=label)
            if ax is time_ax:
                ax.tick_params(axis="x", labelbottom=False)
            else:
                ax.set_xlabel(r"Thickness $H$ (m)")
            ax.set_title(title, loc="left", fontsize=10, pad=5)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=".91", lw=.62)
            for axis, values in ((ax.xaxis, HEIGHTS), (ax.yaxis, ticks)):
                axis.set_major_locator(FixedLocator(values))
                axis.set_major_formatter(StrMethodFormatter(
                    "{x:.2f}" if axis is ax.yaxis and label == r"$D_s/H$" else "{x:g}"
                ))
                axis.set_minor_locator(NullLocator())

        colours = plt.rcParamsDefault["axes.prop_cycle"].by_key()["color"]
        for j, (ell, strength, cf, marker, line, size) in enumerate(series):
            colour = colours[j]
            runs = data[(data.cellfactor == cf) & (data.l == ell) & (data.sigmac == strength)].copy()
            if tuple(runs.H) != HEIGHTS:
                raise ValueError(f"Missing data for ell = {ell}, strength = {strength}.")
            if runs.Kic.nunique() != 1:
                raise ValueError(f"Check toughness values for ell = {ell}, strength = {strength}.")
            runs["rate"] *= days_per_unit
            H = runs.H.to_numpy()
            fit_x = np.geomspace(H.min(), H.max(), 180)
            exponents = []
            point = dict(marker=marker, color=colour, mec=colour,
                         mfc=colour if marker == "s" else "white",
                         mew=.65 if marker == "s" else 1.2,
                         ms=size, ls="none", zorder=10 if marker == "x" else 4+j)
            if marker == "x":
                point["path_effects"] = [pe.Stroke(linewidth=2.2, foreground="white"), pe.Normal()]
            for ax, (variable, *_) in zip(axes, panels):
                values = runs[variable].to_numpy()
                p = np.nan
                if len(H) >= 2:
                    p, y500 = power_law(H, values)
                    ax.plot(fit_x, y500 * (fit_x / 500.0)**p, color=colour, ls=line, lw=1.32)
                exponents.append(p)
                ax.plot(H, values, **point)

            # The same events enter each fit. The exponents must agree
            # with the identity rate = H * (D_s/H) / time.
            p_rate, p_time, p_dist = exponents
            if len(H)>1 and not np.isclose(p_rate, p_dist + int(normalise) - p_time, atol=1.e-10, rtol=0):
                raise ValueError("Inconsistent time, distance and rate exponents.")
            estimates.append(dict(h_over_ell=1/cf, ell_m=ell, sigma_kPa=strength, Kic=runs.Kic.iloc[0], runs=len(H), p_rate=p_rate,
                                  p_time=p_time, **{"p_" + distance_key: p_dist}))

            y = .505 - .193*j
            key.plot([.005, .071], [y, y], color=colour, ls=line, lw=1.32)
            key.plot(.038, y, **point)
            cells = [f"{ell:g}", f"{strength:g}", f"{runs.Kic.iloc[0]:.2f}", f"{1/cf:g}"]
            cells += ([f"{p_rate:.2f}", f"${p_time:.2f}$", f"${p_dist:.2f}$"]
                      if len(H)>1 else ["-", "-", "-"])
            for col, (x, value) in enumerate(zip(cols, cells)):
                key.text(x, y, value, ha="center", va="center", fontsize=9,
                         fontfamily="cmb10" if col == 4 else "cmr10")
        # Extend the axes if any point or fitted line would be clipped.
        for ax in axes:
            y = np.concatenate([line.get_ydata() for line in ax.lines])
            lo, hi = ax.get_ylim()
            if y.min() < lo*1.04 or y.max() > hi/1.04:
                ax.set_ylim(min(lo, y.min()/1.15), max(hi, y.max()*1.15))
                from matplotlib.ticker import LogLocator, FuncFormatter
                ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=12))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:g}"))
    return fig, pd.DataFrame(estimates)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("calving_plot_data.csv"))
    parser.add_argument("--out", type=Path, default=Path.cwd())
    args = parser.parse_args()
    base = args.out
    base.mkdir(exist_ok=True, parents=True)
    runs = select_runs(pd.read_csv(args.csv))
    if not np.allclose(runs.rate, runs.surface_rate_m_per_day):
        raise ValueError("Inconsistent daily rates in input CSV")
    if not np.allclose(runs.distance_ratio, runs.surface_distance_star):
        raise ValueError("Inconsistent normalised distances in input CSV")
    results = []
    for appendix, stem in [(False, "calving_main"), (True, "calving_appendix")]:
        with plt.rc_context(STYLE):
            fig, fits = plot_calving(runs, appendix)
            fits.insert(0, "figure", stem)
            results.append(fits)
            fig.savefig(base / (stem + ".png"), dpi=300)
            fig.savefig(base / (stem + ".pdf"))
            plt.close(fig)
    fits = pd.concat(results, ignore_index=True)
    print(fits.to_string(index=False))
    fits.to_csv(base / "calving_exponents.csv", index=False)
