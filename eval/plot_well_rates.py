"""Extract and plot one trajectory's surface well-rate control schedules."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.constants import N_PRODUCER_WELLS, TEST_INDEX, WELL_NAMES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT.parent / "dataset_v3_hetero")
    parser.add_argument("--trajectory", type=int, default=TEST_INDEX[0])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "eval_results" / "paper")
    args = parser.parse_args()

    source = args.data / "all_action_raw.npy"
    raw = np.load(source, mmap_mode="r")
    if not 0 <= args.trajectory < len(raw):
        raise ValueError(f"Trajectory must be in [0, {len(raw) - 1}]")
    rates = np.array(raw[args.trajectory], copy=True)
    if rates.ndim != 2 or rates.shape[1] != len(WELL_NAMES):
        raise ValueError(f"Unexpected rate dimensions: {rates.shape}")
    if not np.isfinite(rates).all() or np.any(rates < 0):
        raise ValueError("Expected finite, nonnegative raw rate magnitudes")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"well_rates_trajectory_{args.trajectory}"
    weeks = np.arange(rates.shape[0] + 1)
    np.savetxt(
        args.output_dir / f"{stem}.csv",
        np.column_stack((weeks[:-1], weeks[1:], rates)),
        delimiter=",",
        header="week_start,week_end," + ",".join(WELL_NAMES),
        comments="",
        fmt="%.10g",
    )

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.linewidth": 0.65,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 5.3), sharex=True, sharey=True)
    ymax = np.ceil(rates.max() / 500) * 500
    for i, (ax, name) in enumerate(zip(axes.flat, WELL_NAMES)):
        producer = i < N_PRODUCER_WELLS
        color = "#0072B2" if producer else "#D55E00"
        label = f"{name} ({'producer' if producer else 'injector'})"
        ax.stairs(rates[:, i], weeks, baseline=None, color=color, linewidth=1.05, label=label)
        ax.set_xlim(0, weeks[-1])
        ax.set_ylim(-0.025 * ymax, 1.22 * ymax)
        ax.xaxis.set_major_locator(MultipleLocator(52))
        ax.xaxis.set_minor_locator(MultipleLocator(13))
        ax.yaxis.set_major_locator(MultipleLocator(1000))
        ax.grid(axis="y", color="#dddddd", linewidth=0.45)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(which="major", direction="out", length=3, width=0.6)
        ax.tick_params(which="minor", direction="out", length=1.8, width=0.5)
        ax.legend(loc="upper right", frameon=False, fontsize=8.5,
                  handlelength=1.1, borderaxespad=0.25, handletextpad=0.4)
    fig.supxlabel("Time (weeks)", x=0.55, y=0.025)
    fig.supylabel(r"Surface volumetric rate (m$^3$ day$^{-1}$)", x=0.015)
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.11, top=0.985, hspace=0.19, wspace=0.10)
    assert not any(ax.get_title() for ax in axes.flat)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(args.output_dir / f"{stem}.{ext}", dpi=600)
    plt.close(fig)

    ids_path = args.data / "ids.npy"
    source_id = int(np.load(ids_path)[args.trajectory]) if ids_path.exists() else None
    metadata = {
        "trajectory_index_zero_based": args.trajectory,
        "source_simulation_id": source_id,
        "source": str(source.resolve()),
        "well_order": WELL_NAMES,
        "rate_unit": "m^3/day (surface conditions)",
        "rate_convention": "Positive production and injection magnitudes; zero denotes shut-in.",
        "time_convention": "Row t is held constant on [t, t+1) weeks; no smoothing or interpolation.",
        "n_weekly_intervals": len(rates),
        "selection": "First held-out test trajectory" if args.trajectory == TEST_INDEX[0] else "Explicit trajectory index",
        "reproduce": f"python eval/plot_well_rates.py --trajectory {args.trajectory}",
    }
    (args.output_dir / f"{stem}.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    extracted = np.loadtxt(args.output_dir / f"{stem}.csv", delimiter=",", skiprows=1)
    np.testing.assert_array_equal(extracted[:, 2:], rates)
    print(json.dumps(metadata, indent=2))
    print(f"Saved PDF, SVG, 600-dpi PNG, CSV, and metadata to {args.output_dir}")


if __name__ == "__main__":
    main()
