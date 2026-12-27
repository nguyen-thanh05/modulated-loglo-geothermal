"""Animate native-grid simulator/model sections without spatial interpolation.

Example (from the repository root, in the torch environment)::

    python eval/animate_rollout.py

The model runs at its trained (Z, X, Y) resolution. Only exact array slices are
saved for plotting: XY at z=85 m and XZ at y=155 m. No smoothing, zooming,
spatial resampling, or interpolation between timesteps is applied.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.rollout import (  # noqa: E402
    load_dataset,
    load_model,
    mask_wells,
    read_config,
    release_device_memory,
    resolve_checkpoint_path,
    resolve_path,
)
from training.constants import WELL_COORDS, WELL_NAMES  # noqa: E402

CELL_M = 10.0
Z_INDEX = 8
Y_INDEX = 15
INJECTOR_COLOR = "#3678bd"
PRODUCER_COLOR = "#2fa76e"
FIELD_TITLES = (
    "Formation temperature",
    "Fracture temperature",
    "Formation pressure",
    "Fracture pressure",
)
DEFAULT_OUTPUT = (
    REPO_ROOT / "evaluation_results/paper_figures/modulated_loglo_rollout_native.gif"
)


def physical_state(normalized, dataset):
    result = np.asarray(normalized, dtype=np.float32).copy()
    result[:2] = result[:2] * dataset._temp_range + dataset.temp_min
    result[2:] = (result[2:] * dataset._pres_range + dataset.pres_min) / 1000.0
    return result


def native_sections(state):
    """(C, Z, X, Y) -> XY (C, Y, X) and XZ (C, Z, X), by indexing only."""
    return state[:, Z_INDEX, :, :].transpose(0, 2, 1), state[:, :, :, Y_INDEX]


@torch.inference_mode()
def compute_rollout(config, checkpoint, trajectory, device, weight_key, cache_path):
    dataset, data_path = load_dataset(config)
    if not 0 <= trajectory < dataset.n_trajectories:
        raise IndexError(f"Trajectory {trajectory} is outside the dataset")
    shape = tuple(dataset.temp_formation.shape[2:])
    if len(shape) != 3 or shape[0] <= Z_INDEX or shape[2] <= Y_INDEX:
        raise ValueError(f"Grid {shape} cannot provide the requested slices")
    n_states = dataset.n_timesteps + 1
    nz, nx, ny = shape
    truth_xy = np.empty((n_states, 4, ny, nx), dtype=np.float32)
    truth_xz = np.empty((n_states, 4, nz, nx), dtype=np.float32)
    for week in range(n_states):
        truth = np.stack([
            dataset.temp_formation[trajectory, week],
            dataset.temp_frac[trajectory, week],
            dataset.pres_formation[trajectory, week] / 1000.0,
            dataset.pres_frac[trajectory, week] / 1000.0,
        ])
        truth_xy[week], truth_xz[week] = native_sections(truth)

    # Load one initial condition, controls, and static fields. Subsequent states
    # are predictions fed back into the model, with no teacher forcing.
    state = dataset._state_at(trajectory, 0).unsqueeze(0).to(device)
    static = dataset._static_at(trajectory).unsqueeze(0).to(device)
    actions = torch.from_numpy(
        np.array(dataset.action[trajectory], dtype=np.float32, copy=True)
    ).unsqueeze(0)
    actions = (actions - dataset.action_min) / dataset._action_range
    mask_wells(actions)
    actions = actions.to(device)
    prediction_xy = np.empty_like(truth_xy)
    prediction_xz = np.empty_like(truth_xz)
    prediction_xy[0], prediction_xz[0] = truth_xy[0], truth_xz[0]
    print(f"Checkpoint: {checkpoint}", flush=True)
    print(f"Trajectory: {trajectory}; native grid (Z, X, Y): {shape}", flush=True)
    model, adapter = load_model(config, checkpoint, device, weight_key)
    started = time.perf_counter()
    try:
        for timestep in range(dataset.n_timesteps):
            state = adapter.forward(
                model, adapter.build_model_input(state, actions[:, timestep], static)
            )
            if tuple(state.shape[2:]) != shape:
                raise ValueError(f"Model changed grid dimensions: {tuple(state.shape)}")
            if not torch.isfinite(state).all():
                raise FloatingPointError(f"Non-finite prediction at week {timestep + 1}")
            physical = physical_state(state[0].cpu().numpy(), dataset)
            prediction_xy[timestep + 1], prediction_xz[timestep + 1] = native_sections(physical)
            if timestep == 0 or (timestep + 1) % 20 == 0 or timestep + 1 == dataset.n_timesteps:
                print(
                    f"  week {timestep + 1}/{dataset.n_timesteps} "
                    f"({time.perf_counter() - started:.1f}s)",
                    flush=True,
                )
    finally:
        del model, state, static, actions
        release_device_memory(device)

    metadata = {
        "trajectory_index": trajectory,
        "checkpoint_path": str(checkpoint),
        "checkpoint_size": checkpoint.stat().st_size,
        "checkpoint_mtime_ns": checkpoint.stat().st_mtime_ns,
        "weight_key": weight_key,
        "data_path": str(data_path),
        "native_grid_z_x_y": list(shape),
        "xy_slice_z_index": Z_INDEX,
        "xz_slice_y_index": Y_INDEX,
        "cell_size_m": CELL_M,
        "spatial_interpolation": "none",
        "temporal_interpolation": "none",
        "autoregressive_steps": dataset.n_timesteps,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        truth_xy=truth_xy,
        truth_xz=truth_xz,
        prediction_xy=prediction_xy,
        prediction_xz=prediction_xz,
        final_prediction=physical,
        metadata=np.asarray(json.dumps(metadata)),
    )
    print(f"Saved native sections: {cache_path}", flush=True)
    return truth_xy, truth_xz, prediction_xy, prediction_xz, metadata


def load_or_compute(args, config, checkpoint, cache_path, device):
    if cache_path.is_file() and not args.refresh:
        with np.load(cache_path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"]))
            expected = {
                "trajectory_index": args.trajectory,
                "checkpoint_path": str(checkpoint),
                "checkpoint_size": checkpoint.stat().st_size,
                "checkpoint_mtime_ns": checkpoint.stat().st_mtime_ns,
                "weight_key": args.weight_key,
                "data_path": str(resolve_path(config["data"]["path"])),
                "xy_slice_z_index": Z_INDEX,
                "xz_slice_y_index": Y_INDEX,
            }
            if all(metadata.get(key) == value for key, value in expected.items()):
                print(f"Reusing native sections: {cache_path}", flush=True)
                return tuple(np.array(archive[name]) for name in (
                    "truth_xy", "truth_xz", "prediction_xy", "prediction_xz"
                )) + (metadata,)
        print("Cache metadata changed; recomputing.", flush=True)
    return compute_rollout(
        config, checkpoint, args.trajectory, device, args.weight_key, cache_path
    )


def draw_wells(axis, plane, z_m, y_m):
    for (x_index, y_index), name in zip(WELL_COORDS, WELL_NAMES):
        if plane == "xz" and y_index != Y_INDEX:
            continue
        x_m = (x_index + 0.5) * CELL_M
        well_y = (y_index + 0.5) * CELL_M if plane == "xy" else z_m
        injector = name.startswith("Inj")
        color = INJECTOR_COLOR if injector else PRODUCER_COLOR
        if plane == "xz":
            axis.axvline(x_m, color=color, linewidth=0.7, alpha=0.8, zorder=3)
        axis.plot(
            x_m, well_y, "^" if injector else "o",
            markersize=5.7 if plane == "xy" else 4.8,
            markerfacecolor="white", markeredgecolor=color,
            markeredgewidth=1.35, linestyle="none", zorder=5,
        )
    axis.axhline(y_m if plane == "xy" else z_m, color="0.2", ls="--", lw=0.9, zorder=4)


def make_figure(arrays, metadata, temperature_limits, pressure_limits):
    nz, nx, ny = metadata["native_grid_z_x_y"]
    x_max, y_max, z_max = nx * CELL_M, ny * CELL_M, nz * CELL_M
    z_m, y_m = (Z_INDEX + 0.5) * CELL_M, (Y_INDEX + 0.5) * CELL_M
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure = plt.figure(figsize=(16, 9), dpi=100, facecolor="white")
    grid = figure.add_gridspec(
        4, 4, left=0.113, right=0.9825, bottom=0.117, top=0.86,
        wspace=0.285, hspace=0.23,
    )
    axes = grid.subplots(squeeze=False)
    images = []
    temperature_norm = Normalize(*temperature_limits)
    pressure_norm = Normalize(*pressure_limits)
    for row, values in enumerate(arrays):
        plane = "xy" if row < 2 else "xz"
        vertical_max = y_max if plane == "xy" else z_max
        for column, axis in enumerate(axes[row]):
            # Exact native cells are rendered as solid rectangles. In particular,
            # imshow's default antialiased / bilinear display is disabled.
            im = axis.imshow(
                values[0, column], origin="lower", extent=(0, x_max, 0, vertical_max),
                cmap="RdYlBu_r" if column < 2 else "viridis",
                norm=temperature_norm if column < 2 else pressure_norm,
                aspect="auto", interpolation="none", resample=False,
            )
            assert im.get_array().shape == values.shape[-2:]
            assert im.get_interpolation() == "none" and not im.get_resample()
            images.append(im)
            axis.set_xticks([0, x_max / 2, x_max])
            axis.set_yticks([0, vertical_max / 2, vertical_max])
            axis.tick_params(axis="both", labelsize=9, length=3, pad=2)
            axis.set_xlabel("x (m)", labelpad=2, fontsize=10)
            if column == 0:
                axis.set_ylabel("y (m)" if plane == "xy" else "z (m)", fontsize=10)
            else:
                axis.tick_params(labelleft=False)
            if row == 0:
                axis.set_title(FIELD_TITLES[column], fontsize=13, pad=6)
            for spine in axis.spines.values():
                spine.set_linewidth(0.7)
                spine.set_color("0.25")
            draw_wells(axis, plane, z_m, y_m)

    # Keep row labels away from the axes, and x labels clear of the next row.
    for row in range(4):
        bounds = axes[row, 0].get_position()
        figure.text(
            0.042, bounds.y0 + bounds.height / 2,
            "Ground truth" if row % 2 == 0 else "Modulated LOGLO-FNO",
            rotation=90, va="center", ha="center", fontsize=10,
        )
    for first_row, label in ((0, f"xy  ·  z = {z_m:g} m"), (2, f"xz  ·  y = {y_m:g} m")):
        upper = axes[first_row, 0].get_position().y1
        lower = axes[first_row + 1, 0].get_position().y0
        figure.text(0.018, (upper + lower) / 2, label, rotation=90,
                    ha="center", va="center", fontsize=11, fontweight="bold")

    title = figure.text(
        0.50, 0.963, "3-year autoregressive rollout   ·   year 0.00",
        ha="center", va="center", fontsize=19, fontweight="bold",
    )
    handles = [
        Line2D([], [], marker="^", ls="none", markerfacecolor="white",
               markeredgecolor=INJECTOR_COLOR, markeredgewidth=1.5, markersize=8, label="Injector"),
        Line2D([], [], marker="o", ls="none", markerfacecolor="white",
               markeredgecolor=PRODUCER_COLOR, markeredgewidth=1.5, markersize=7, label="Producer"),
        Line2D([], [], color="0.2", ls="--", lw=1, label="Other-plane cut"),
    ]
    figure.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.995, 0.985),
                  ncol=3, frameon=False, fontsize=10, columnspacing=1.7, handletextpad=0.6)
    progress_axis = figure.add_axes((0.26, 0.914, 0.46, 0.017))
    progress_axis.set(xlim=(0, 3), ylim=(0, 1), xticks=[0, 1, 2, 3], yticks=[])
    progress_axis.set_facecolor("#ebebeb")
    progress_axis.tick_params(axis="x", length=0, labelsize=9, pad=1)
    for spine in progress_axis.spines.values():
        spine.set_visible(False)
    progress = progress_axis.barh(0.5, 0, height=1, color="#5685b3", align="center")[0]
    for x, width, image_index, label in (
        (0.10, 0.435, 0, "Temperature (°C)"),
        (0.56, 0.435, 2, "Pressure (MPa)"),
    ):
        colorbar_axis = figure.add_axes((x, 0.067, width, 0.012))
        colorbar = figure.colorbar(images[image_index], cax=colorbar_axis, orientation="horizontal")
        colorbar.ax.tick_params(labelsize=9, length=3, pad=2)
        colorbar.set_label(label, fontsize=11, labelpad=4)
    return figure, images, title, progress


def render_gif(output, arrays, metadata, args):
    # One pressure scale for every frame, plane, field, and simulator/model row.
    pressure_low = min(float(values[:, 2:].min()) for values in arrays)
    pressure_high = max(float(values[:, 2:].max()) for values in arrays)
    pressure_limits = (
        float(np.floor(pressure_low)), float(np.ceil(pressure_high))
    )
    if pressure_limits[0] == pressure_limits[1]:
        pressure_limits = (pressure_limits[0] - 1, pressure_limits[1] + 1)
    temperature_limits = (25.0, 171.0)
    figure, images, title, progress = make_figure(
        arrays, metadata, temperature_limits, pressure_limits
    )
    last_week = arrays[0].shape[0] - 1
    weeks = list(range(0, last_week + 1, args.stride))
    if weeks[-1] != last_week:
        weeks.append(last_week)
    frames = []
    durations = [args.frame_ms] * len(weeks)
    durations[0] += 500
    durations[-1] += 1170
    try:
        for number, week in enumerate(weeks):
            for row, values in enumerate(arrays):
                for column in range(4):
                    images[row * 4 + column].set_data(values[week, column])
            title.set_text(f"3-year autoregressive rollout   ·   year {week / 52:.2f}")
            progress.set_width(week / 52)
            figure.canvas.draw()
            pixels = np.asarray(figure.canvas.buffer_rgba())[:, :, :3]
            rgb = Image.fromarray(pixels)
            if number in (0, len(weeks) // 2, len(weeks) - 1):
                rgb.save(output.with_name(f"{output.stem}_week{week:03d}.png"))
            # Dithering is disabled so the GIF does not texture uniform cells.
            frames.append(rgb.quantize(colors=256, method=Image.Quantize.MEDIANCUT,
                                       dither=Image.Dither.NONE))
            if number % 20 == 0 or number == len(weeks) - 1:
                print(f"  rendered frame {number + 1}/{len(weeks)} (week {week})", flush=True)
        frames[0].save(
            output, save_all=True, append_images=frames[1:], duration=durations,
            loop=0, optimize=False, disposal=2,
        )
    finally:
        plt.close(figure)
    metadata.update({
        "frame_weeks": weeks,
        "frame_duration_ms": durations,
        "gif_pixels": [1600, 900],
        "native_xy_shape": list(arrays[0].shape[-2:]),
        "native_xz_shape": list(arrays[2].shape[-2:]),
        "temperature_limits_c": temperature_limits,
        "pressure_limits_mpa": pressure_limits,
        "matplotlib_interpolation": "none",
        "matplotlib_resample": False,
    })
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with Image.open(output) as gif:
        if gif.n_frames != len(weeks) or gif.size != (1600, 900):
            raise RuntimeError("GIF frame count or dimensions differ from the rendered output")
        for frame in range(gif.n_frames):
            gif.seek(frame)
            gif.load()
    print(f"Saved {output} ({len(weeks)} frames, {output.stat().st_size:,} bytes)", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/modulated_loglo.yml")
    parser.add_argument("--checkpoint-root", default="checkpoints/Question_1")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--trajectory", type=int, default=392)
    parser.add_argument("--weight-key", choices=("ema_model", "model"), default="ema_model")
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--stride", type=int, default=2, help="Show every Nth native weekly state")
    parser.add_argument("--frame-ms", type=int, default=80)
    parser.add_argument("--refresh", action="store_true", help="Recompute cached model rollout")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.stride < 1 or args.frame_ms < 10:
        raise ValueError("--stride must be positive and --frame-ms must be at least 10")
    config = read_config(resolve_path(args.config))
    checkpoint = resolve_checkpoint_path(config, args.seed, resolve_path(args.checkpoint_root))
    output = resolve_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cache_path = output.parent / f"rollout_native_traj{args.trajectory}_seed{args.seed}.npz"
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    truth_xy, truth_xz, prediction_xy, prediction_xz, metadata = load_or_compute(
        args, config, checkpoint, cache_path, device
    )
    metadata["seed"] = args.seed
    render_gif(output, (truth_xy, prediction_xy, truth_xz, prediction_xz), metadata, args)


if __name__ == "__main__":
    main()
