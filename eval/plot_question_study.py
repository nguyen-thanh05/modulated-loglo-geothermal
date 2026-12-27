"""Plots and halfway/final tables for the architecture and training-recipe study.

Question 1 uses the full-recipe rollouts. Question 2 pairs those with the
MSE-only rollouts, then compares leave-one-out ablations of modulated LOGLO-FNO.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUESTION1 = REPO_ROOT / "evaluation_results" / "question_study" / "question1"
DEFAULT_QUESTION2 = REPO_ROOT / "evaluation_results" / "question_study" / "question2"
DEFAULT_OUTPUT = REPO_ROOT / "evaluation_results" / "question_study"
PAPER_DIR = REPO_ROOT / "evaluation_results" / "paper_figures"

CHANNEL_LABELS = {
    "T_form": "Formation temperature",
    "T_frac": "Fracture temperature",
    "P_form": "Formation pressure",
    "P_frac": "Fracture pressure",
}

ARCHITECTURES = (
    ("modulated_loglo", "modulated_loglo_mse_only", "Modulated LOGLO-FNO", "#0072B2"),
    ("vanilla_loglo", "vanilla_loglo_mse_only", "Vanilla LOGLO-FNO", "#E69F00"),
    ("fno_m4x16x8_h128", "fno_m4x16x8_h128_mse_only", "FNO-3D (4×16×8, h128)", "#009E73"),
    ("fno_m8x32x16_h64", "fno_m8x32x16_h64_mse_only", "FNO-3D (8×32×16, h64)", "#CC79A7"),
    ("ufno", "ufno_mse_only", "U-FNO", "#D55E00"),
    ("unet", "unet_mse_only", "UNet3D", "#56B4E9"),
)

ABLATIONS = (
    ("modulated_loglo", "question1", "Full recipe", "#0072B2"),
    ("modulated_loglo_no_h1", "question2", "No H1", "#E69F00"),
    ("modulated_loglo_no_mbe", "question2", "No mass balance", "#009E73"),
    ("modulated_loglo_no_spectral", "question2", "No spectral", "#CC79A7"),
    ("modulated_loglo_no_pushforward", "question2", "No pushforward", "#D55E00"),
)

SCALE_FREE_METRICS = (
    ("relative_l2", "Relative L2", "Relative L2 error"),
    ("relative_l2_mean_deducted", "Mean-deducted relative L2", "Mean-deducted relative L2"),
    ("rmse_normalized", "Normalized RMSE", "Normalized RMSE"),
)
PHYSICAL_METRIC = ("rmse_physical", "Physical RMSE", "RMSE")

FULL_COLOR = "#0072B2"
MSE_COLOR = "#D55E00"
METRIC_KEYS = (
    "relative_l2",
    "relative_l2_mean_deducted",
    "rmse_normalized",
    "rmse_physical",
)
BAND_NOTE = (
    "Solid or dashed line: mean over seeds of the trajectory-averaged error. "
    "Shading: minimum to maximum across seeds."
)


def resolve_path(raw_path):
    path = Path(raw_path)
    if path.is_absolute():
        return path.resolve()
    return (REPO_ROOT / path).resolve()


def load_metrics(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing rollout metrics: {path}")
    with np.load(path, allow_pickle=False) as archive:
        weeks = (
            np.asarray(archive["target_state_indices"], dtype=np.int64)
            if "target_state_indices" in archive.files
            else np.asarray(archive["rollout_timesteps"], dtype=np.int64) + 1
        )
        metric_keys = (
            "relative_l2",
            "relative_l2_mean_deducted",
            "rmse_normalized",
            "rmse_physical",
        )
        missing = [key for key in metric_keys if key not in archive.files]
        if missing:
            raise KeyError(f"{path} is missing {missing}. Re-run eval/rollout.py.")
        result = {
            "weeks": weeks,
            "seeds": np.asarray(archive["seeds"], dtype=np.int64),
            "trajectory_indices": np.asarray(archive["trajectory_indices"], dtype=np.int64),
            "channel_names": np.asarray(archive["channel_names"]).astype(str).tolist(),
            "channel_units": np.asarray(archive["channel_units_physical"]).astype(str).tolist(),
            "n_parameters": int(archive["n_parameters"]),
            **{key: np.asarray(archive[key], dtype=np.float64) for key in metric_keys},
        }
    return result


def load_named(root, name):
    return load_metrics(root / name / "metrics.npz")


def finite_mean(array, axis):
    """Mean of finite entries. An all-missing slice stays NaN, without a warning."""
    finite = np.isfinite(array)
    count = finite.sum(axis=axis)
    total = np.sum(np.where(finite, array, 0.0), axis=axis)
    out = np.full(count.shape, np.nan, dtype=np.float64)
    np.divide(total, count, out=out, where=count > 0)
    return out


def seed_curves(values, channel, divergence):
    """Finite-seed mean and min/max, plus weeks where any rollout is non-finite.

    Divergence is read from relative L2. Mean-deducted L2 is also NaN when the
    target is spatially constant, and that is not a diverged rollout.
    """
    slab = values[:, :, :, channel]
    diverged_traj = ~np.isfinite(divergence[:, :, :, channel])
    per_seed = finite_mean(slab, axis=1)
    per_seed[diverged_traj.any(axis=1)] = np.inf
    finite = np.where(np.isfinite(per_seed), per_seed, np.nan)
    return (
        finite_mean(finite, axis=0),
        finite_min(finite, axis=0),
        finite_max(finite, axis=0),
        ~np.isfinite(per_seed).all(axis=0),
    )


def finite_min(array, axis):
    filled = np.where(np.isfinite(array), array, np.inf)
    reduced = filled.min(axis=axis)
    return np.where(np.isfinite(reduced), reduced, np.nan)


def finite_max(array, axis):
    filled = np.where(np.isfinite(array), array, -np.inf)
    reduced = filled.max(axis=axis)
    return np.where(np.isfinite(reduced), reduced, np.nan)


def milestone_weeks(weeks):
    """Halfway and final predicted weeks. Halfway is week N/2 of an N-week rollout."""
    half_week = int(weeks[len(weeks) // 2 - 1])
    return half_week, int(weeks[-1])


def week_position(weeks, week):
    matches = np.flatnonzero(weeks == week)
    if matches.size != 1:
        raise ValueError(f"Week {week} not found in {weeks[:3]}...{weeks[-3:]}")
    return int(matches[0])


def per_seed_at(values, time_index, channels, divergence):
    """Mean over trajectories and the requested channels, one value per seed.

    A seed is ∞ if any of those trajectories has a non-finite relative L2.
    """
    selected = values[:, :, time_index][:, :, list(channels)]
    diverged = divergence[:, :, time_index][:, :, list(channels)]
    per_channel = finite_mean(selected, axis=1)
    per_seed = finite_mean(per_channel, axis=1)
    per_seed[(~np.isfinite(diverged)).any(axis=(1, 2))] = np.inf
    return per_seed


def mean_std(per_seed):
    finite = np.asarray(per_seed, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return float("nan"), float("nan")
    if finite.size == 1:
        return float(finite[0]), float("nan")
    return float(finite.mean()), float(finite.std(ddof=1))


def fmt_summary(per_seed, seeds):
    """Mean ± std over finite seeds. Non-finite seeds are written as ∞."""
    per_seed = np.asarray(per_seed, dtype=np.float64)
    finite = np.isfinite(per_seed)
    parts = []
    if finite.any():
        parts.append(fmt_pm(*mean_std(per_seed)))
    notes = []
    for seed, value, ok in zip(seeds, per_seed, finite):
        if ok:
            continue
        notes.append(f"seed {int(seed)}: −∞" if np.isneginf(value) else f"seed {int(seed)}: ∞")
    if notes:
        parts.append("(" + "; ".join(notes) + ")")
    return " ".join(parts) if parts else "∞"


def fmt_pm(mean, std):
    if not np.isfinite(mean):
        return "∞" if np.isposinf(mean) else "−∞" if np.isneginf(mean) else "n/a"
    if not np.isfinite(std):
        return f"{mean:.4f}"
    scale = max(abs(mean), abs(std), 1e-12)
    if scale >= 100:
        return f"{mean:.1f} ± {std:.1f}"
    if scale >= 10:
        return f"{mean:.2f} ± {std:.2f}"
    if scale >= 1:
        return f"{mean:.3f} ± {std:.3f}"
    return f"{mean:.4f} ± {std:.4f}"


def fmt_params(n_parameters):
    return f"{n_parameters / 1e6:.2f}M"


def diverged_counts(result, time_index):
    """Trajectories whose relative L2 is non-finite on any channel, per seed."""
    relative = result["relative_l2"][:, :, time_index]
    return (~np.isfinite(relative)).any(axis=-1).sum(axis=1)


def stability_table(runs):
    """runs: list of (label, result). Cells are week-78 → week-156 diverged counts."""
    reference = runs[0][1]
    seeds = [str(int(seed)) for seed in reference["seeds"]]
    half_week, final_week = milestone_weeks(reference["weeks"])
    half_index = week_position(reference["weeks"], half_week)
    final_index = week_position(reference["weeks"], final_week)
    rows = []
    for label, result in runs:
        total = int(result["trajectory_indices"].shape[0])
        early = diverged_counts(result, half_index)
        late = diverged_counts(result, final_index)
        rows.append([
            label,
            *[f"{int(start)}→{int(stop)}/{total}" for start, stop in zip(early, late)],
        ])
    return markdown_table(
        ["Run", *[f"Seed {seed} (week {half_week}→{final_week})" for seed in seeds]],
        rows,
    )


def markdown_table(headers, rows):
    header = "| " + " | ".join(headers) + " |"
    rule = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join([header, rule, *body])


def channel_heading(name, unit=None):
    label = CHANNEL_LABELS.get(name, name)
    if unit:
        return f"{label} ({unit})"
    return label


def draw_band(axis, weeks, mean, lower, upper, *, color, label, linewidth, linestyle="-"):
    axis.plot(weeks, mean, color=color, lw=linewidth, ls=linestyle, label=label, zorder=3)
    axis.fill_between(weeks, lower, upper, color=color, alpha=0.18, linewidth=0, zorder=2)


def finish_time_axis(axis, weeks, half_week, *, mark_half=True):
    axis.set_xlim(int(weeks[0]), int(weeks[-1]))
    if mark_half:
        axis.axvline(half_week, color="0.45", ls=":", lw=0.9, zorder=1)
    axis.grid(True, alpha=0.28)
    axis.set_xlabel("Week")


def zero_floor(axis):
    _, top = axis.get_ylim()
    axis.set_ylim(0.0, top if top > 0 else 1.0)


def mark_divergence(axis, weeks, diverged):
    """Black triangles at the top of the axes on weeks with a non-finite seed mean."""
    if not np.any(diverged):
        return False
    _, top = axis.get_ylim()
    axis.plot(
        np.asarray(weeks)[diverged],
        np.full(int(np.count_nonzero(diverged)), top),
        linestyle="none",
        marker="^",
        color="black",
        markersize=5.5,
        zorder=5,
        clip_on=False,
    )
    return True


def finite_peak(values):
    finite = np.asarray(values)[np.isfinite(values)]
    if finite.size == 0:
        return 0.0
    return float(finite.max())


def ylabel_for(metric_key, unit=None):
    if metric_key == "relative_l2":
        return "Relative L2"
    if metric_key == "relative_l2_mean_deducted":
        return "Mean-deducted relative L2"
    if metric_key == "rmse_normalized":
        return "Normalized RMSE"
    if metric_key == "rmse_physical":
        return f"RMSE ({unit})"
    raise KeyError(metric_key)


def plot_overlay(
    series,
    metric_key,
    title,
    output_path,
    ylabel=None,
    *,
    figsize=(14.5, 9.2),
    dpi=180,
    show_title=True,
    mark_half=True,
    layout_rect=None,
):
    reference = series[0][1]
    weeks = reference["weeks"]
    half_week, _final_week = milestone_weeks(weeks)
    names = reference["channel_names"]
    units = reference["channel_units"]
    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex=True)
    saw_divergence = False
    for channel, axis in enumerate(axes.ravel()):
        diverged = np.zeros(len(weeks), dtype=bool)
        for label, result, color, linewidth in series:
            mean, lower, upper, seed_diverged = seed_curves(
                result[metric_key], channel, result["relative_l2"],
            )
            diverged |= seed_diverged
            draw_band(
                axis, weeks, mean, lower, upper,
                color=color, label=label, linewidth=linewidth,
            )
        axis.set_title(channel_heading(names[channel], units[channel] if metric_key == "rmse_physical" else None))
        axis.set_ylabel(ylabel or ylabel_for(metric_key, units[channel]))
        finish_time_axis(axis, weeks, half_week, mark_half=mark_half)
        zero_floor(axis)
        saw_divergence = mark_divergence(axis, weeks, diverged) or saw_divergence
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if saw_divergence:
        handles.append(plt.Line2D(
            [], [], linestyle="none", marker="^", color="black", markersize=6,
            label="Non-finite seed mean",
        ))
        labels.append("Non-finite seed mean")
    if show_title:
        fig.suptitle(title, fontsize=14)
    if layout_rect is None:
        layout_rect = (0.0, 0.08, 1.0, 0.94 if show_title else 1.0)
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=layout_rect)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {output_path}")


def plot_paper_relative_l2(runs, output_path):
    """Large title-free Question 1 relative-L2 figure, without the halfway marker."""
    series = [
        (label, result, color, 3.1 if key == "modulated_loglo" else 2.15)
        for (key, _, label, color), (_, result) in zip(ARCHITECTURES, runs)
    ]
    with plt.rc_context({
        "font.size": 16,
        "axes.titlesize": 18,
        "axes.labelsize": 16,
        "legend.fontsize": 14,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "axes.linewidth": 1.15,
        "xtick.major.width": 1.05,
        "ytick.major.width": 1.05,
        "xtick.major.size": 5.5,
        "ytick.major.size": 5.5,
    }):
        plot_overlay(
            series,
            "relative_l2",
            "",
            output_path,
            figsize=(17.2, 11.6),
            dpi=300,
            show_title=False,
            mark_half=False,
            layout_rect=(0.0, 0.075, 1.0, 1.0),
        )


# Shared ceiling for the Question 2 paper figure. A week above this, or with a
# non-finite seed, is drawn only as an unstable marker.
Q2_RELATIVE_L2_CAP = 0.2
DOTTED = (0, (1.1, 1.7))
# Baselines first, modulated LOGLO-FNO last.
PAPER_Q2_ORDER = (
    "fno_m4x16x8_h128",
    "fno_m8x32x16_h64",
    "ufno",
    "unet",
    "vanilla_loglo",
    "modulated_loglo",
)


def hide_unstable(mean, lower, upper, diverged, cap):
    """Remove the curve on unstable weeks so it is not drawn together with the marker."""
    mean = np.asarray(mean, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    unstable = np.asarray(diverged, dtype=bool) | ~np.isfinite(mean) | (mean > cap)
    return (
        np.where(unstable, np.nan, mean),
        np.where(unstable, np.nan, lower),
        np.where(unstable, np.nan, upper),
        unstable,
    )


def paper_row_label(label):
    """Two lines so the bold name stays readable without a wide left margin."""
    return {
        "FNO-3D (4×16×8, h128)": "FNO-3D\n(4×16×8, h128)",
        "FNO-3D (8×32×16, h64)": "FNO-3D\n(8×32×16, h64)",
        "Vanilla LOGLO-FNO": "Vanilla\nLOGLO-FNO",
        "Modulated LOGLO-FNO": "Modulated\nLOGLO-FNO",
    }.get(label, label)


def paper_q2_rows(pairs):
    by_label = {label: (full, mse) for label, full, mse in pairs}
    rows = []
    for key in PAPER_Q2_ORDER:
        match = next(item for item in ARCHITECTURES if item[0] == key)
        label, color = match[2], match[3]
        full, mse = by_label[label]
        rows.append((label, full, mse, color))
    return rows


def unstable_mark_mask(unstable, stride=6):
    """Segment endpoints plus a short stride, so a long unstable run stays readable."""
    unstable = np.asarray(unstable, dtype=bool)
    if not np.any(unstable):
        return unstable
    prev = np.concatenate(([False], unstable[:-1]))
    nxt = np.concatenate((unstable[1:], [False]))
    chosen = unstable & (~prev | ~nxt)
    chosen[np.flatnonzero(unstable)[::stride]] = True
    return chosen


def plot_paper_q2_relative_l2(pairs, output_path, y_cap=Q2_RELATIVE_L2_CAP):
    """Title-free Question 2 figure: six model rows, solid combined loss, dotted MSE only."""
    rows = paper_q2_rows(pairs)
    reference = rows[0][1]
    weeks = reference["weeks"]
    names = reference["channel_names"]
    y_ticks = np.linspace(0.0, y_cap, 5)
    with plt.rc_context({
        "font.size": 13,
        "axes.titlesize": 15,
        "axes.labelsize": 14,
        "legend.fontsize": 15,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "axes.linewidth": 1.05,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.major.size": 5.0,
        "ytick.major.size": 5.0,
        "axes.axisbelow": True,
        "lines.dash_capstyle": "round",
        "axes.labelweight": "medium",
    }):
        fig, axes = plt.subplots(
            len(rows),
            len(names),
            figsize=(16.4, 15.2),
            sharex=True,
            sharey=True,
            gridspec_kw={"wspace": 0.08, "hspace": 0.46},
        )
        fig.supylabel("Relative L2", fontsize=15)
        saw_unstable = False
        for row, (label, full, mse, color) in enumerate(rows):
            axes[row, 0].set_ylabel(
                paper_row_label(label),
                rotation=0,
                ha="right",
                va="center",
                fontsize=15,
                fontweight="bold",
                labelpad=14,
                color="black",
                linespacing=1.05,
            )
            for channel in range(len(names)):
                axis = axes[row, channel]
                unstable = np.zeros(len(weeks), dtype=bool)
                for result, linestyle, linewidth in (
                    (mse, DOTTED, 2.35),
                    (full, "-", 2.45),
                ):
                    mean, lower, upper, seed_diverged = seed_curves(
                        result["relative_l2"], channel, result["relative_l2"],
                    )
                    shown_mean, shown_lower, shown_upper, series_unstable = hide_unstable(
                        mean, lower, upper, seed_diverged, y_cap,
                    )
                    unstable |= series_unstable
                    draw_band(
                        axis, weeks, shown_mean, shown_lower, shown_upper,
                        color=color, label=None, linewidth=linewidth, linestyle=linestyle,
                    )
                axis.set_ylim(0.0, y_cap)
                axis.set_yticks(y_ticks)
                axis.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
                finish_time_axis(axis, weeks, half_week=0, mark_half=False)
                axis.set_xticks([20, 40, 60, 80, 100, 120, 140])
                if row == 0:
                    axis.set_title(channel_heading(names[channel]))
                if row != len(rows) - 1:
                    axis.set_xlabel("")
                axis.tick_params(labelleft=(channel == 0))
                marks = unstable_mark_mask(unstable)
                if np.any(marks):
                    saw_unstable = True
                    axis.plot(
                        np.asarray(weeks)[marks],
                        np.full(int(np.count_nonzero(marks)), y_cap),
                        linestyle="none",
                        marker="^",
                        color="black",
                        markersize=6.5,
                        markeredgewidth=0.6,
                        zorder=6,
                        clip_on=False,
                    )
        handles = [
            plt.Line2D([], [], color="black", lw=2.45, linestyle="-", label="Our combined loss"),
            plt.Line2D(
                [], [], color="black", lw=2.35, linestyle=DOTTED,
                dash_capstyle="round", label="MSE only",
            ),
        ]
        if saw_unstable:
            handles.append(plt.Line2D(
                [], [], linestyle="none", marker="^", color="black", markersize=8,
                label="Unstable",
            ))
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=3,
            frameon=False,
            handlelength=3.4,
            columnspacing=1.6,
            borderaxespad=0.2,
        )
        fig.subplots_adjust(left=0.155, right=0.99, top=0.955, bottom=0.055)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print(f"Saved {output_path}")


def plot_recipe_grid(pairs, metric_key, title, output_path):
    weeks = pairs[0][1]["weeks"]
    half_week, _final_week = milestone_weeks(weeks)
    names = pairs[0][1]["channel_names"]
    units = pairs[0][1]["channel_units"]
    fig, axes = plt.subplots(
        len(pairs), len(names), figsize=(16.5, 15.5), sharex=True,
    )
    panel_peak = np.zeros((len(pairs), len(names)), dtype=np.float64)
    diverged_by_panel = [[np.zeros(len(weeks), dtype=bool) for _ in names] for _ in pairs]
    for row, (label, full, mse) in enumerate(pairs):
        for channel in range(len(names)):
            axis = axes[row, channel]
            for result, color, style, legend in (
                (full, FULL_COLOR, "-", "Full recipe"),
                (mse, MSE_COLOR, "--", "MSE only"),
            ):
                mean, lower, upper, seed_diverged = seed_curves(
                    result[metric_key], channel, result["relative_l2"],
                )
                diverged_by_panel[row][channel] |= seed_diverged
                panel_peak[row, channel] = max(panel_peak[row, channel], finite_peak(upper))
                draw_band(
                    axis, weeks, mean, lower, upper,
                    color=color,
                    label=legend if row == 0 and channel == 0 else None,
                    linewidth=1.8,
                    linestyle=style,
                )
            finish_time_axis(axis, weeks, half_week)
            if row == 0:
                unit = units[channel] if metric_key == "rmse_physical" else None
                axis.set_title(channel_heading(names[channel], unit))
            if channel == 0:
                axis.set_ylabel(label, fontsize=8)
            if row != len(pairs) - 1:
                axis.set_xlabel("")
    saw_divergence = False
    for row in range(len(pairs)):
        for channel in range(len(names)):
            top = float(panel_peak[row, channel])
            axes[row, channel].set_ylim(0.0, top * 1.12 if top > 0 else 1.0)
            saw_divergence = mark_divergence(
                axes[row, channel], weeks, diverged_by_panel[row][channel],
            ) or saw_divergence
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if saw_divergence:
        handles.append(plt.Line2D(
            [], [], linestyle="none", marker="^", color="black", markersize=6,
            label="Non-finite seed mean",
        ))
        labels.append("Non-finite seed mean")
    fig.suptitle(title, fontsize=15)
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0.0, 0.035, 1.0, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def metric_columns(result, metric_key, time_index, channel_groups):
    cells = []
    for channels in channel_groups:
        per_seed = per_seed_at(
            result[metric_key], time_index, channels, result["relative_l2"],
        )
        cells.append(fmt_summary(per_seed, result["seeds"]))
    return cells


def grouped_channels(channel_names, include_macro, physical=False):
    groups = [([index], name) for index, name in enumerate(channel_names)]
    headers = [channel_heading(name) for name in channel_names]
    if physical:
        temperature = [index for index, name in enumerate(channel_names) if name.startswith("T_")]
        pressure = [index for index, name in enumerate(channel_names) if name.startswith("P_")]
        groups.append((temperature, "T mean"))
        groups.append((pressure, "P mean"))
        headers.extend(["Temperature mean", "Pressure mean"])
    elif include_macro:
        groups.append((list(range(len(channel_names))), "macro"))
        headers.append("Four-channel mean")
    return groups, headers


def table_for_metric(results, metric_key, weeks, include_params, physical=False):
    channel_names = results[0][1]["channel_names"]
    groups, group_headers = grouped_channels(
        channel_names, include_macro=not physical, physical=physical,
    )
    channel_groups = [channels for channels, _ in groups]
    sections = []
    for week in milestone_weeks(weeks):
        time_index = week_position(weeks, week)
        headers = ["Architecture"]
        if include_params:
            headers.append("Parameters")
        headers.extend(group_headers)
        rows = []
        for label, result in results:
            row = [label]
            if include_params:
                row.append(fmt_params(result["n_parameters"]))
            row.extend(metric_columns(result, metric_key, time_index, channel_groups))
            rows.append(row)
        sections.append((week, markdown_table(headers, rows)))
    return sections


def recipe_tables(pairs, metric_key, physical=False):
    full_ref = pairs[0][1]
    weeks = full_ref["weeks"]
    groups, group_headers = grouped_channels(
        full_ref["channel_names"], include_macro=not physical, physical=physical,
    )
    channel_groups = [channels for channels, _ in groups]
    sections = []
    delta_sections = []
    for week in milestone_weeks(weeks):
        time_index = week_position(weeks, week)
        headers = ["Architecture", "Recipe", *group_headers]
        rows = []
        delta_rows = []
        for label, full, mse in pairs:
            rows.append([label, "Full recipe", *metric_columns(full, metric_key, time_index, channel_groups)])
            rows.append([label, "MSE only", *metric_columns(mse, metric_key, time_index, channel_groups)])
            delta = []
            for channels in channel_groups:
                full_seeds = per_seed_at(
                    full[metric_key], time_index, channels, full["relative_l2"],
                )
                mse_seeds = per_seed_at(
                    mse[metric_key], time_index, channels, mse["relative_l2"],
                )
                delta.append(fmt_summary(full_seeds - mse_seeds, full["seeds"]))
            delta_rows.append([label, *delta])
        sections.append((week, markdown_table(headers, rows)))
        delta_headers = ["Architecture", *group_headers]
        delta_sections.append((week, markdown_table(delta_headers, delta_rows)))
    return sections, delta_sections


def write_question1(results, output_path, plot_dir):
    weeks = results[0][1]["weeks"]
    seeds = results[0][1]["seeds"].tolist()
    trajectories = results[0][1]["trajectory_indices"]
    half_week, final_week = milestone_weeks(weeks)
    lines = [
        "# Question 1 — architecture comparison",
        "",
        "All models were trained with the full recipe (weighted MSE, H1, mass balance, "
        "spectral loss, and multi-step pushforward). Rollouts are autoregressive over "
        f"weeks 1–{final_week} on held-out trajectories {int(trajectories[0])}–{int(trajectories[-1])} "
        f"({len(trajectories)} trajectories). Seeds: {seeds}.",
        "",
        "Each table cell is the mean over those trajectories for one seed, summarized as "
        "mean ± sample standard deviation across seeds. Lower is better. If a seed's "
        "trajectory mean is non-finite, that seed is reported as ∞ and is left out of the "
        "± summary. The stability table counts non-finite trajectories at week "
        f"{half_week} and week {final_week}. Black triangles on a plot sit at the top of "
        "the axes on weeks where at least one seed mean is non-finite; the line itself "
        "is the mean of the seeds that stayed finite, so a diverged run does not hide "
        "the others.",
        "",
        "Relative L2 is `||prediction − target||_2 / ||target||_2` over the spatial axes, "
        "per channel. Mean-deducted relative L2 subtracts each field's own spatial mean "
        "from the prediction and from the target before the same ratio, so a uniform bias "
        "does not count. Where the target channel is spatially constant the ratio is "
        "undefined and that trajectory is left out of the average. RMSE is the spatial "
        "root-mean-square error. Physical RMSE is in °C for temperature and kPa for "
        "pressure. Normalized RMSE uses the training min–max scaling.",
        "",
        f"The dotted vertical line on the plots is week {half_week}. {BAND_NOTE}",
        "",
        "## Plots",
        "",
        f"- [Relative L2]({plot_dir}/q1_relative_l2.png)",
        f"- [Physical RMSE]({plot_dir}/q1_rmse_physical.png)",
        f"- [Normalized RMSE]({plot_dir}/q1_rmse_normalized.png)",
        f"- [Mean-deducted relative L2]({plot_dir}/q1_mean_deducted_l2.png)",
        "",
        "## Rollout stability",
        "",
        "Counts are non-finite trajectories, written as week "
        f"{half_week} → week {final_week}.",
        "",
        stability_table(results),
        "",
    ]
    metric_plan = (
        ("relative_l2", "Relative L2", False),
        ("relative_l2_mean_deducted", "Mean-deducted relative L2", False),
        ("rmse_normalized", "Normalized RMSE", False),
        ("rmse_physical", "Physical RMSE", True),
    )
    for key, title, physical in metric_plan:
        lines.append(f"## {title}")
        lines.append("")
        for week, table in table_for_metric(
            results, key, weeks, include_params=True, physical=physical,
        ):
            lines.append(f"### Week {week}")
            lines.append("")
            lines.append(table)
            lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {output_path}")


def write_question2(pairs, ablations, output_path, plot_dir):
    full = pairs[0][1]
    weeks = full["weeks"]
    seeds = full["seeds"].tolist()
    trajectories = full["trajectory_indices"]
    half_week, final_week = milestone_weeks(weeks)
    lines = [
        "# Question 2 — training recipe and leave-one-out ablation",
        "",
        "Every architecture is trained twice: once with the full recipe and once with "
        "MSE only (no H1, no mass balance, no spectral loss, no pushforward). The "
        "leave-one-out study keeps the modulated LOGLO-FNO architecture and removes one "
        "ingredient at a time from the full recipe.",
        "",
        f"Rollouts cover weeks 1–{final_week} on trajectories {int(trajectories[0])}–{int(trajectories[-1])} "
        f"({len(trajectories)} trajectories). Seeds: {seeds}. Cells are mean ± sample "
        "standard deviation across seeds of the trajectory-averaged error. Lower is better. "
        "A seed whose mean is non-finite is reported as ∞ and is left out of the ± band. "
        "The stability table counts non-finite trajectories at the halfway week and the "
        "final week.",
        "",
        "In the full-minus-MSE tables, a negative value means the full recipe has lower "
        "error than MSE-only training. In the ablation-minus-full tables, a positive value "
        "means removing that ingredient increased the error.",
        "",
        f"The dotted vertical line on the plots is week {half_week}. {BAND_NOTE}",
        "",
        "## Plots",
        "",
        "### Full recipe versus MSE only",
        "",
        f"- [Relative L2]({plot_dir}/q2_recipe_relative_l2.png)",
        f"- [Physical RMSE]({plot_dir}/q2_recipe_rmse_physical.png)",
        f"- [Normalized RMSE]({plot_dir}/q2_recipe_rmse_normalized.png)",
        f"- [Mean-deducted relative L2]({plot_dir}/q2_recipe_mean_deducted_l2.png)",
        "",
    ]
    if ablations:
        lines.extend([
            "### Leave-one-out ablation (modulated LOGLO-FNO)",
            "",
            f"- [Relative L2]({plot_dir}/q2_ablation_relative_l2.png)",
            f"- [Physical RMSE]({plot_dir}/q2_ablation_rmse_physical.png)",
            f"- [Normalized RMSE]({plot_dir}/q2_ablation_rmse_normalized.png)",
            f"- [Mean-deducted relative L2]({plot_dir}/q2_ablation_mean_deducted_l2.png)",
            "",
        ])
    else:
        lines.extend([
            "The leave-one-out rollouts are not included here. The full-recipe versus "
            "MSE-only comparison below is complete, including runs whose error is non-finite.",
            "",
        ])
    lines.extend([
        "Metric definitions match Question 1: relative L2, mean-deducted relative L2 "
        "(spatial mean removed from prediction and target), normalized RMSE, and physical "
        "RMSE (°C or kPa).",
        "",
        "## Rollout stability",
        "",
        "Counts are non-finite trajectories, written as week "
        f"{half_week} → week {final_week}.",
        "",
        stability_table(
            [(f"{label}, full recipe", full) for label, full, _mse in pairs]
            + [(f"{label}, MSE only", mse) for label, _full, mse in pairs]
            + ([(f"Modulated LOGLO-FNO, {label}", result) for label, result in ablations[1:]] if ablations else [])
        ),
        "",
    ])
    metric_plan = (
        ("relative_l2", "Relative L2", False),
        ("relative_l2_mean_deducted", "Mean-deducted relative L2", False),
        ("rmse_normalized", "Normalized RMSE", False),
        ("rmse_physical", "Physical RMSE", True),
    )
    lines.append("## Full recipe versus MSE only")
    lines.append("")
    for key, title, physical in metric_plan:
        lines.append(f"### {title}")
        lines.append("")
        value_tables, delta_tables = recipe_tables(pairs, key, physical=physical)
        for week, table in value_tables:
            lines.append(f"#### Week {week}")
            lines.append("")
            lines.append(table)
            lines.append("")
        lines.append(f"#### Full − MSE (negative means the full recipe is better)")
        lines.append("")
        for week, table in delta_tables:
            lines.append(f"Week {week}:")
            lines.append("")
            lines.append(table)
            lines.append("")

    if ablations:
        lines.append("## Leave-one-out ablation (modulated LOGLO-FNO)")
        lines.append("")
        for key, title, physical in metric_plan:
            lines.append(f"### {title}")
            lines.append("")
            for week, table in table_for_metric(
                ablations, key, weeks, include_params=False, physical=physical,
            ):
                lines.append(f"#### Week {week}")
                lines.append("")
                lines.append(table)
                lines.append("")
            lines.append("#### Ablation − full recipe (positive means removing the ingredient hurt)")
            lines.append("")
            groups, group_headers = grouped_channels(
                ablations[0][1]["channel_names"], include_macro=not physical, physical=physical,
            )
            channel_groups = [channels for channels, _ in groups]
            full_result = ablations[0][1]
            for week in (half_week, final_week):
                time_index = week_position(weeks, week)
                rows = []
                for label, result in ablations[1:]:
                    cells = []
                    for channels in channel_groups:
                        delta = per_seed_at(
                            result[key], time_index, channels, result["relative_l2"],
                        ) - per_seed_at(
                            full_result[key], time_index, channels, full_result["relative_l2"],
                        )
                        cells.append(fmt_summary(delta, result["seeds"]))
                    rows.append([label, *cells])
                lines.append(f"Week {week}:")
                lines.append("")
                lines.append(markdown_table(["Variant", *group_headers], rows))
                lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {output_path}")


def require_same_protocol(runs):
    reference = runs[0]
    for run in runs[1:]:
        if not np.array_equal(run["seeds"], reference["seeds"]):
            raise ValueError(f"Seed mismatch: {run['seeds']} vs {reference['seeds']}")
        if not np.array_equal(run["trajectory_indices"], reference["trajectory_indices"]):
            raise ValueError("Trajectory index mismatch across runs")
        if not np.array_equal(run["weeks"], reference["weeks"]):
            raise ValueError("Rollout week mismatch across runs")
        if run["channel_names"] != reference["channel_names"]:
            raise ValueError("Channel name mismatch across runs")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot and tabulate the Question 1 / Question 2 rollout study.",
    )
    parser.add_argument("--question1", type=str, default=str(DEFAULT_QUESTION1))
    parser.add_argument("--question2", type=str, default=str(DEFAULT_QUESTION2))
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT))
    return parser.parse_args()


def main():
    args = parse_args()
    question1_root = resolve_path(args.question1)
    question2_root = resolve_path(args.question2)
    output_root = resolve_path(args.output)
    plot_dir = output_root / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "legend.fontsize": 10,
        "axes.grid": False,
    })

    q1_runs = [(label, load_named(question1_root, key)) for key, _, label, _ in ARCHITECTURES]
    q2_mse = {
        mse_key: load_named(question2_root, mse_key)
        for _, mse_key, _, _ in ARCHITECTURES
    }
    pairs = []
    for key, mse_key, label, _color in ARCHITECTURES:
        full = load_named(question1_root, key)
        pairs.append((label, full, q2_mse[mse_key]))
    ablations = []
    missing_ablations = []
    for key, source, label, _color in ABLATIONS:
        root = question1_root if source == "question1" else question2_root
        metrics_path = root / key / "metrics.npz"
        if metrics_path.is_file():
            ablations.append((label, load_metrics(metrics_path)))
        else:
            missing_ablations.append(key)
    if missing_ablations:
        print("Leave-one-out metrics not ready:", ", ".join(missing_ablations))
        ablations = None

    require_same_protocol([run for _, run in q1_runs])
    require_same_protocol([run for _label, full, mse in pairs for run in (full, mse)])
    if ablations:
        require_same_protocol([run for _, run in ablations])

    overlay_metrics = (
        ("relative_l2", "Relative L2 over the rollout", "q1_relative_l2.png", "q2_ablation_relative_l2.png"),
        ("rmse_physical", "Physical RMSE over the rollout", "q1_rmse_physical.png", "q2_ablation_rmse_physical.png"),
        ("rmse_normalized", "Normalized RMSE over the rollout", "q1_rmse_normalized.png", "q2_ablation_rmse_normalized.png"),
        ("relative_l2_mean_deducted", "Mean-deducted relative L2 over the rollout", "q1_mean_deducted_l2.png", "q2_ablation_mean_deducted_l2.png"),
    )
    q1_series = [
        (label, result, color, 2.6 if key == "modulated_loglo" else 1.7)
        for (key, _, label, color), (_, result) in zip(ARCHITECTURES, q1_runs)
    ]
    for metric_key, title, q1_name, ablation_name in overlay_metrics:
        plot_overlay(
            q1_series, metric_key,
            f"Question 1 — {title} (full recipe)",
            plot_dir / q1_name,
        )
        if ablations:
            ablation_series = [
                (label, result, color, 2.6 if key == "modulated_loglo" else 1.7)
                for (key, _, label, color), (_, result) in zip(ABLATIONS, ablations)
            ]
            plot_overlay(
                ablation_series, metric_key,
                f"Question 2 — leave-one-out ablation, {title}",
                plot_dir / ablation_name,
            )

    recipe_metrics = (
        ("relative_l2", "Question 2 — full recipe vs MSE only, relative L2", "q2_recipe_relative_l2.png"),
        ("rmse_physical", "Question 2 — full recipe vs MSE only, physical RMSE", "q2_recipe_rmse_physical.png"),
        ("rmse_normalized", "Question 2 — full recipe vs MSE only, normalized RMSE", "q2_recipe_rmse_normalized.png"),
        ("relative_l2_mean_deducted", "Question 2 — full recipe vs MSE only, mean-deducted relative L2", "q2_recipe_mean_deducted_l2.png"),
    )
    for metric_key, title, name in recipe_metrics:
        plot_recipe_grid(pairs, metric_key, title, plot_dir / name)

    write_question1(q1_runs, output_root / "question1_tables.md", "plots")
    write_question2(pairs, ablations, output_root / "question2_tables.md", "plots")
    plot_paper_relative_l2(q1_runs, PAPER_DIR / "q1_relative_l2.png")
    plot_paper_q2_relative_l2(pairs, PAPER_DIR / "q2_relative_l2.png")


if __name__ == "__main__":
    main()
