"""Stacked well-row showcase for the paper.

xz section at y = 155 m, depth increasing downward. Each block is one
test trajectory at one week: the simulator above Modulated LOGLO-FNO,
and formation and fracture temperature and pressure across the columns.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rollout import (  # noqa: E402
    load_dataset,
    load_model,
    load_rollout_batch,
    read_config,
    release_device_memory,
    resolve_checkpoint_path,
)
from training.constants import WELL_COORDS, WELL_NAMES


SEED = 2026
CONFIG_PATH = REPO_ROOT / "configs" / "modulated_loglo.yml"
CHECKPOINT_ROOT = REPO_ROOT / "checkpoints" / "Question_1"
OUTPUT_DIR = REPO_ROOT / "evaluation_results" / "paper_figures"
FIGURE_STEM = "showcase_center_sections"
CONTACT_SHEET_PATH = OUTPUT_DIR / "showcase_contact_sheet.png"

# Different realizations and well schedules, ordered along the rollout.
# 392 early and symmetric, 358 left-heavy, 355 right-heavy, 399 late.
CASES = (
    (392, 52),
    (358, 78),
    (355, 104),
    (399, 156),
)

CONTACT_TRAJECTORIES = (355, 358, 366, 390, 392, 395, 398, 399)
CONTACT_WEEKS = (52, 78, 104)

CELL_M = 10.0
NZ, NX, NY = 16, 64, 32
Y_SLICE = 15
X_MAX = NX * CELL_M
Z_MAX = NZ * CELL_M
# Layer index 0 is the top. The wellbore stops at the base of layer 13.
# The open interval is layer 2 through layer 13.
WELL_TD_LAYER = 13
PERF_TOP_LAYER = 2
WELL_TD_M = (WELL_TD_LAYER + 1) * CELL_M
PERF_TOP_M = PERF_TOP_LAYER * CELL_M

TEMPERATURE_LIMITS = (25.0, 170.0)
CHANNEL_NAMES = ("T_form", "T_frac", "P_form", "P_frac")
COLUMN_TITLES = (
    "Formation\ntemperature",
    "Fracture\ntemperature",
    "Formation\npressure",
    "Fracture\npressure",
)
COLUMN_KIND = ("temperature", "temperature", "pressure", "pressure")
MODEL_LABEL = "Modulated\nLOGLO-FNO"

INJECTOR_COLOR = "#2563eb"
PRODUCER_COLOR = "#059669"
LINE_NEUTRAL = "#1c1917"

# Figure geometry in inches. The section is 640 m by 160 m.
# LEFT clears the trajectory label and the depth axis. RIGHT clears a
# per-block pressure colorbar, because each realization sits at its own MPa.
PANEL_W = 2.10
PANEL_H = PANEL_W * (Z_MAX / X_MAX)
COL_GAP = 0.12
ROW_GAP = 0.11
BLOCK_GAP = 0.28
LEFT = 2.10
RIGHT = 0.55
BOTTOM = 0.74
HEADER = 0.64
ROW_LABEL_X = 1.22
# Rotated depth label, left of the tick numbers and centered on each pair.
DEPTH_LABEL_X = 1.58


def year_label(week):
    years = week / 52.0
    if abs(years - round(years)) < 0.05:
        return f"{int(round(years))} yr"
    return f"{years:.1f} yr"


def cache_path(trajectory_index, week):
    return OUTPUT_DIR / f"showcase_traj{trajectory_index}_seed{SEED}_w{week}.npz"


def wells_on_section():
    rows = []
    for (x_index, y_index), name in zip(WELL_COORDS, WELL_NAMES):
        if int(y_index) != Y_SLICE:
            continue
        kind = "injector" if str(name).startswith("Inj") else "producer"
        rows.append((int(x_index), str(name), kind))
    rows.sort(key=lambda item: item[0])
    return rows


def section(volume):
    """(Z, X, Y) -> (Z, X), depth along rows and x along columns."""
    return np.asarray(volume[:, :, Y_SLICE], dtype=np.float32)


def to_physical(normalized, dataset):
    """Normalized (4, Z, X, Y) to °C, °C, MPa, MPa."""
    physical = np.empty_like(normalized, dtype=np.float32)
    physical[0] = normalized[0] * dataset._temp_range + dataset.temp_min
    physical[1] = normalized[1] * dataset._temp_range + dataset.temp_min
    physical[2] = (normalized[2] * dataset._pres_range + dataset.pres_min) / 1000.0
    physical[3] = (normalized[3] * dataset._pres_range + dataset.pres_min) / 1000.0
    return physical


def simulator_state(dataset, trajectory_index, week):
    return np.stack([
        np.asarray(dataset.temp_formation[trajectory_index, week], dtype=np.float32),
        np.asarray(dataset.temp_frac[trajectory_index, week], dtype=np.float32),
        np.asarray(dataset.pres_formation[trajectory_index, week], dtype=np.float32) / 1000.0,
        np.asarray(dataset.pres_frac[trajectory_index, week], dtype=np.float32) / 1000.0,
    ])


def relative_l2(prediction, target):
    scores = []
    for channel in range(prediction.shape[0]):
        difference = prediction[channel] - target[channel]
        denominator = np.linalg.norm(target[channel].ravel())
        scores.append(float(np.linalg.norm(difference.ravel()) / max(denominator, 1e-12)))
    return scores


def simulator_label(trajectory_index, week):
    return f"Trajectory {trajectory_index}\nSimulator at step {week}"


def pressure_limits_for_case(truth, prediction):
    """Absolute MPa limits for one realization, shared by simulator and model.

    The high end is the upper body of the section, not the single hottest well
    cell, so the injection halo uses the colormap and the well cell can saturate.
    """
    samples = [
        section(volume[channel]).ravel()
        for volume in (truth, prediction)
        for channel in (2, 3)
    ]
    values = np.concatenate(samples)
    low = float(np.quantile(values, 0.05))
    high = float(np.quantile(values, 0.98))
    low = float(np.floor(low * 2.0) / 2.0)
    high = float(np.ceil(high * 2.0) / 2.0)
    if high - low < 2.5:
        mid = 0.5 * (low + high)
        low = float(np.floor((mid - 1.25) * 2.0) / 2.0)
        high = float(np.ceil((mid + 1.25) * 2.0) / 2.0)
    return low, high


def pressure_ticks(low, high):
    span = high - low
    step = 1.0 if span <= 6.0 else 2.0
    start = np.ceil(low / step) * step
    ticks = np.arange(start, high + 0.01 * step, step)
    if ticks.size < 2:
        ticks = np.array([low, high], dtype=np.float64)
    return ticks


def style_axis(axis, show_x, show_y):
    axis.set_xlim(0, X_MAX)
    axis.set_ylim(Z_MAX, 0.0)
    axis.set_xticks([0, 320, 640])
    axis.set_yticks([0, 80, 160])
    axis.tick_params(labelsize=8, length=2.6, width=0.6, pad=1.4)
    if show_x:
        labels = axis.set_xticklabels(["0", "320", "640"])
        labels[0].set_ha("left")
        labels[1].set_ha("center")
        labels[2].set_ha("right")
    if not show_x:
        axis.tick_params(labelbottom=False)
    if not show_y:
        axis.tick_params(labelleft=False)
    for spine in axis.spines.values():
        spine.set_linewidth(0.6)


def meters_for_points(points):
    """Stroke width in meters for a line of `points` on a panel of PANEL_W."""
    return points / 72.0 / PANEL_W * X_MAX


def vertical_bar(axis, x_m, y0, y1, width_pt, color, zorder):
    """Rectangle centered on x_m. Strokes of different widths share this center."""
    half = 0.5 * meters_for_points(width_pt)
    axis.add_patch(Rectangle(
        (x_m - half, y0),
        2.0 * half,
        y1 - y0,
        facecolor=color,
        edgecolor="none",
        linewidth=0,
        zorder=zorder,
        clip_on=False,
    ))


def draw_wells(axis, label_names):
    for x_index, name, kind in wells_on_section():
        x_m = (x_index + 0.5) * CELL_M
        color = INJECTOR_COLOR if kind == "injector" else PRODUCER_COLOR
        marker = "^" if kind == "injector" else "o"
        vertical_bar(axis, x_m, 0.0, WELL_TD_M, 0.95, "white", 4)
        vertical_bar(axis, x_m, 0.0, WELL_TD_M, 0.42, color, 5)
        vertical_bar(axis, x_m, PERF_TOP_M, WELL_TD_M, 1.55, "white", 6)
        vertical_bar(axis, x_m, PERF_TOP_M, WELL_TD_M, 0.90, color, 7)
        axis.scatter(
            [x_m], [-5.0],
            marker=marker, s=16, facecolor=color, edgecolor="white",
            linewidths=0.4, zorder=8, clip_on=False,
        )
        if label_names:
            axis.text(
                x_m, -16.0, name,
                ha="center", va="bottom", fontsize=6.5, color=color,
                clip_on=False, zorder=9,
            )


def inches(x, y, width, height, fig_w, fig_h):
    return [x / fig_w, y / fig_h, width / fig_w, height / fig_h]


def add_horizontal_colorbar(figure, image, x, width, y, label, ticks, fig_w, fig_h):
    axis = figure.add_axes(inches(x, y, width, 0.12, fig_w, fig_h))
    colorbar = figure.colorbar(image, cax=axis, orientation="horizontal")
    colorbar.set_ticks(ticks)
    colorbar.ax.tick_params(labelsize=8, length=2.4, width=0.6, pad=1.2)
    colorbar.outline.set_linewidth(0.6)
    colorbar.ax.set_xlabel(label, fontsize=9, labelpad=1)
    return colorbar


def legend_handles():
    return [
        Line2D(
            [], [], linestyle="none", marker="^", markersize=7,
            markerfacecolor=INJECTOR_COLOR, markeredgecolor="white",
            markeredgewidth=0.5, label="Injector",
        ),
        Line2D(
            [], [], linestyle="none", marker="o", markersize=6.5,
            markerfacecolor=PRODUCER_COLOR, markeredgecolor="white",
            markeredgewidth=0.5, label="Producer",
        ),
        Line2D([], [], color=LINE_NEUTRAL, linewidth=0.6, label="Wellbore"),
        Line2D([], [], color=LINE_NEUTRAL, linewidth=1.3, label="Perforated layers"),
    ]


def figure_size(n_cases):
    fig_w = LEFT + 4 * PANEL_W + 3 * COL_GAP + RIGHT
    fig_h = (
        BOTTOM
        + n_cases * (2 * PANEL_H + ROW_GAP)
        + max(n_cases - 1, 0) * BLOCK_GAP
        + HEADER
    )
    return fig_w, fig_h


def block_origin(case_number, n_cases, fig_h):
    """Bottom, in inches, of the prediction row. Case 0 is the top block."""
    reverse_slot = n_cases - 1 - case_number
    return BOTTOM + reverse_slot * (2 * PANEL_H + ROW_GAP + BLOCK_GAP)


@torch.inference_mode()
def rollout_at_week(model, adapter, dataset, trajectory_index, week, device):
    """Autoregressive state at `week`, normalized, shape (C, Z, X, Y)."""
    states, actions, static = load_rollout_batch(dataset, [trajectory_index], device)
    if week < 1 or week > dataset.n_timesteps:
        raise ValueError(f"Week {week} is outside 1..{dataset.n_timesteps}")
    state = states[:, 0]
    target = states[:, week]
    for timestep in range(week):
        state = adapter.forward(
            model,
            adapter.build_model_input(state, actions[:, timestep], static),
        )
        done = timestep + 1
        if done == 1 or done % 20 == 0 or done == week:
            print(f"  trajectory {trajectory_index} week {done}/{week}", flush=True)
    prediction = state[0].detach().float().cpu().numpy()
    target_np = target[0].detach().float().cpu().numpy()
    return prediction, target_np


def load_cached(trajectory_index, week):
    path = cache_path(trajectory_index, week)
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as archive:
        prediction = np.asarray(archive["prediction"], dtype=np.float32)
    print(f"Reusing {path}")
    return prediction


def compute_predictions(dataset, cases, device, refresh):
    pending = []
    predictions = {}
    for trajectory_index, week in cases:
        if refresh:
            pending.append((trajectory_index, week))
            continue
        cached = load_cached(trajectory_index, week)
        if cached is None:
            pending.append((trajectory_index, week))
        else:
            predictions[(trajectory_index, week)] = cached
    if not pending:
        return predictions

    config = read_config(CONFIG_PATH)
    checkpoint_path = resolve_checkpoint_path(config, SEED, CHECKPOINT_ROOT)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
    print(f"Rolling out {len(pending)} case(s) from {checkpoint_path}")
    model, adapter = load_model(config, checkpoint_path, device, "ema_model")
    try:
        for trajectory_index, week in pending:
            normalized, _target = rollout_at_week(
                model, adapter, dataset, trajectory_index, week, device,
            )
            physical = to_physical(normalized, dataset)
            path = cache_path(trajectory_index, week)
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                path,
                prediction=physical,
                trajectory_index=np.asarray(trajectory_index, dtype=np.int64),
                seed=np.asarray(SEED, dtype=np.int64),
                week=np.asarray(week, dtype=np.int64),
                checkpoint_path=np.asarray(str(checkpoint_path)),
            )
            print(f"Saved {path}")
            predictions[(trajectory_index, week)] = physical
    finally:
        del model
        release_device_memory(device)
    return predictions


def add_pressure_colorbar(figure, image, x, y, height, low, high, fig_w, fig_h):
    axis = figure.add_axes(inches(x, y, 0.09, height, fig_w, fig_h))
    colorbar = figure.colorbar(image, cax=axis, orientation="vertical")
    ticks = pressure_ticks(low, high)
    colorbar.set_ticks(ticks)
    colorbar.ax.set_yticklabels([f"{tick:.0f}" if float(tick).is_integer() else f"{tick:g}" for tick in ticks])
    colorbar.ax.tick_params(labelsize=7, length=2.2, width=0.5, pad=1.0)
    colorbar.outline.set_linewidth(0.5)
    colorbar.ax.set_ylabel("MPa", fontsize=8, labelpad=1)
    return colorbar


def plot_figure(cases, truths, predictions):
    n_cases = len(cases)
    fig_w, fig_h = figure_size(n_cases)
    temperature_norm = Normalize(*TEMPERATURE_LIMITS)
    cmaps = {"temperature": "jet", "pressure": "viridis"}
    figure = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    temperature_image = None

    for case_number, ((trajectory_index, week), truth, prediction) in enumerate(
        zip(cases, truths, predictions)
    ):
        pressure_span = pressure_limits_for_case(truth, prediction)
        print(
            f"Trajectory {trajectory_index} step {week} pressure scale "
            f"{pressure_span[0]:.1f}–{pressure_span[1]:.1f} MPa"
        )
        pressure_norm = Normalize(*pressure_span)
        prediction_bottom = block_origin(case_number, n_cases, fig_h)
        simulator_bottom = prediction_bottom + PANEL_H + ROW_GAP
        sources = (
            (0, simulator_bottom, truth),
            (1, prediction_bottom, prediction),
        )
        for row, bottom, volume in sources:
            for column, title in enumerate(COLUMN_TITLES):
                field_kind = COLUMN_KIND[column]
                left = LEFT + column * (PANEL_W + COL_GAP)
                axis = figure.add_axes(inches(left, bottom, PANEL_W, PANEL_H, fig_w, fig_h))
                norm = temperature_norm if field_kind == "temperature" else pressure_norm
                image = axis.imshow(
                    section(volume[column]),
                    origin="upper",
                    cmap=cmaps[field_kind],
                    norm=norm,
                    interpolation="nearest",
                    extent=(0.0, X_MAX, Z_MAX, 0.0),
                    aspect="equal",
                )
                show_x = case_number == n_cases - 1 and row == 1
                style_axis(axis, show_x, column == 0)
                draw_wells(axis, label_names=(row == 0))
                if show_x:
                    axis.set_xlabel("x (m)", fontsize=9, labelpad=1)
                if column == 0:
                    label = simulator_label(trajectory_index, week) if row == 0 else MODEL_LABEL
                    figure.text(
                        ROW_LABEL_X / fig_w,
                        (bottom + 0.5 * PANEL_H) / fig_h,
                        label,
                        ha="right",
                        va="center",
                        fontsize=7.5,
                        linespacing=1.08,
                    )
                if row == 0 and column == 0:
                    temperature_image = image
                if row == 1 and column == 3:
                    pressure_bar_x = left + PANEL_W + 0.07
                    add_pressure_colorbar(
                        figure, image, pressure_bar_x, prediction_bottom,
                        2 * PANEL_H + ROW_GAP, *pressure_span, fig_w, fig_h,
                    )
                if case_number == 0 and row == 0:
                    figure.text(
                        (left + 0.5 * PANEL_W) / fig_w,
                        (simulator_bottom + PANEL_H + 0.28) / fig_h,
                        title,
                        ha="center",
                        va="bottom",
                        fontsize=9.5,
                        linespacing=1.02,
                    )
        pair_center = prediction_bottom + PANEL_H + 0.5 * ROW_GAP
        figure.text(
            DEPTH_LABEL_X / fig_w,
            pair_center / fig_h,
            "Depth (m)",
            rotation=90,
            ha="center",
            va="center",
            fontsize=8,
        )
        del trajectory_index

    pair_width = 2 * PANEL_W + COL_GAP
    add_horizontal_colorbar(
        figure, temperature_image, LEFT, pair_width, 0.16,
        "Temperature (°C)", [40, 70, 100, 130, 160], fig_w, fig_h,
    )
    pressure_left = LEFT + 2 * (PANEL_W + COL_GAP)
    legend = figure.legend(
        handles=legend_handles(),
        loc="upper center",
        bbox_to_anchor=(
            (pressure_left + 0.5 * pair_width) / fig_w,
            0.42 / fig_h,
        ),
        frameon=False,
        fontsize=8.5,
        ncol=2,
        borderaxespad=0.0,
        handletextpad=0.45,
        columnspacing=1.05,
        handlelength=1.7,
        labelspacing=0.35,
    )
    legend.set_in_layout(False)
    return figure


def plot_contact_sheet(dataset):
    """Ground-truth formation temperature on the well row, for choosing cases."""
    n_rows = len(CONTACT_TRAJECTORIES)
    n_cols = len(CONTACT_WEEKS)
    panel_w = 2.55
    panel_h = panel_w * (Z_MAX / X_MAX)
    left = 0.55
    bottom = 0.42
    header = 0.48
    col_gap = 0.16
    row_gap = 0.32
    fig_w = left + n_cols * panel_w + (n_cols - 1) * col_gap + 0.15
    fig_h = bottom + n_rows * panel_h + (n_rows - 1) * row_gap + header
    figure = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    norm = Normalize(*TEMPERATURE_LIMITS)
    image = None
    for row, trajectory_index in enumerate(CONTACT_TRAJECTORIES):
        for column, week in enumerate(CONTACT_WEEKS):
            volume = np.asarray(
                dataset.temp_formation[trajectory_index, week], dtype=np.float32,
            )
            slab = section(volume)
            cold = slab < 80.0
            print(
                f"traj {trajectory_index} week {week}: "
                f"coldL {cold[:, :32].mean():.2f} coldR {cold[:, 32:].mean():.2f} "
                f"std {slab.std():.1f}",
                flush=True,
            )
            y = bottom + (n_rows - 1 - row) * (panel_h + row_gap)
            x = left + column * (panel_w + col_gap)
            axis = figure.add_axes(inches(x, y, panel_w, panel_h, fig_w, fig_h))
            image = axis.imshow(
                slab,
                origin="upper",
                cmap="jet",
                norm=norm,
                interpolation="nearest",
                extent=(0.0, X_MAX, Z_MAX, 0.0),
                aspect="equal",
            )
            style_axis(axis, row == n_rows - 1, column == 0)
            draw_wells(axis, label_names=True)
            if row == n_rows - 1:
                axis.set_xlabel("x (m)", fontsize=8)
            if column == 0:
                axis.set_ylabel("Depth (m)", fontsize=8)
                figure.text(
                    0.04 / fig_w,
                    (y + 0.5 * panel_h) / fig_h,
                    str(trajectory_index),
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=9,
                )
            if row == 0:
                axis.set_title(year_label(week), fontsize=11, pad=8)
    colorbar_axis = figure.add_axes(inches(left, 0.12, n_cols * panel_w + (n_cols - 1) * col_gap, 0.10, fig_w, fig_h))
    colorbar = figure.colorbar(image, cax=colorbar_axis, orientation="horizontal")
    colorbar.set_label("Formation temperature (°C)", fontsize=9)
    colorbar.ax.tick_params(labelsize=8)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(CONTACT_SHEET_PATH, dpi=140, facecolor="white")
    plt.close(figure)
    print(f"Saved {CONTACT_SHEET_PATH}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot the stacked well-row showcase, or the selection contact sheet.",
    )
    parser.add_argument(
        "--contact-sheet",
        action="store_true",
        help="Write the ground-truth contact sheet and exit.",
    )
    parser.add_argument("--refresh", action="store_true", help="Recompute cached rollouts.")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    plt.rcParams.update({
        "font.size": 9,
        "axes.labelsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    config = read_config(CONFIG_PATH)
    dataset, _data_path = load_dataset(config)
    if args.contact_sheet:
        plot_contact_sheet(dataset)
        return
    if not CASES:
        raise SystemExit(
            "CASES is empty. Run with --contact-sheet, choose trajectories, then set CASES."
        )

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Device: {device}")
    predictions = compute_predictions(dataset, CASES, device, args.refresh)
    truths = []
    ordered_predictions = []
    for trajectory_index, week in CASES:
        truth = simulator_state(dataset, trajectory_index, week)
        prediction = predictions[(trajectory_index, week)]
        if prediction.shape != truth.shape:
            raise ValueError(
                f"Trajectory {trajectory_index}: prediction shape {prediction.shape} "
                f"does not match simulator shape {truth.shape}"
            )
        scores = relative_l2(prediction, truth)
        print(
            f"Trajectory {trajectory_index} week {week} physical relative L2: "
            + ", ".join(f"{name} {score:.4f}" for name, score in zip(CHANNEL_NAMES, scores))
        )
        truths.append(truth)
        ordered_predictions.append(prediction)

    figure = plot_figure(CASES, truths, ordered_predictions)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        output_path = OUTPUT_DIR / f"{FIGURE_STEM}.{suffix}"
        figure.savefig(output_path, dpi=220, facecolor="white")
        print(f"Saved {output_path}")
    plt.close(figure)


if __name__ == "__main__":
    main()
