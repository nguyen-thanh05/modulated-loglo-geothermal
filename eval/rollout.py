"""Autoregressive rollouts for one or more model configs."""

from __future__ import annotations

import argparse
import copy
import gc
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.checkpointing import check_state_normalization
from training.constants import CHANNEL_NAMES, WELL_COORDS
from training.dataset import ARDataset
from training.model_adapters import create_adapter
from training.model_factory import create_model


DEFAULT_CONFIG_DIR = REPO_ROOT / "configs"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "evaluation_results" / "rollouts"
DEFAULT_SEEDS = (5, 42, 2026)
CHANNEL_UNITS_PHYSICAL = ("degC", "degC", "kPa", "kPa")
# Normalized fields are O(1). Beyond this the rollout has left the physical range
# and a further FFT step can overflow, so the trajectory is marked diverged.
DIVERGED_PREDICTION_ABS = 1.0e4
METRIC_NAMES = (
    "relative_l2",
    "relative_l2_mean_deducted",
    "rmse_normalized",
    "rmse_physical",
    "absolute_error_max_normalized",
    "absolute_error_min_normalized",
    "absolute_error_max_physical",
    "absolute_error_min_physical",
)


def resolve_path(path_value):
    path = Path(path_value)
    if path.is_absolute():
        return path.resolve()
    return (REPO_ROOT / path).resolve()


def expand_config_paths(raw_paths):
    if raw_paths is None:
        paths = sorted(DEFAULT_CONFIG_DIR.glob("*.yml"))
        if not paths:
            raise FileNotFoundError(f"No YAML configs in {DEFAULT_CONFIG_DIR}")
        return [path.resolve() for path in paths]

    expanded = []
    for raw_path in raw_paths:
        if glob.has_magic(raw_path):
            pattern = Path(raw_path)
            if not pattern.is_absolute():
                pattern = REPO_ROOT / pattern
            matches = sorted(Path(match).resolve() for match in glob.glob(str(pattern)))
            if not matches:
                raise FileNotFoundError(f"Config pattern matched nothing: {raw_path}")
            expanded.extend(matches)
        else:
            expanded.append(resolve_path(raw_path))
    return expanded


def read_config(config_path):
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    for key in ("data", "model", "checkpoints"):
        if key not in config:
            raise KeyError(f"{config_path} is missing '{key}'")
    return config


def inject_seed_into_paths(config, seed):
    seeded = copy.deepcopy(config)
    checkpoints = seeded["checkpoints"]
    seed_dir = f"seed{seed}"
    if "running_dir" in checkpoints:
        checkpoints["running_dir"] = os.path.join(
            checkpoints["running_dir"], seed_dir, ""
        )
    final_dir, final_name = os.path.split(checkpoints["final_path"])
    checkpoints["final_path"] = os.path.join(final_dir, seed_dir, final_name)
    return seeded


def resolve_checkpoint_path(config, seed, checkpoint_root):
    final_name = os.path.basename(config["checkpoints"]["final_path"])
    if checkpoint_root is not None:
        seeded_path = checkpoint_root / f"seed{seed}" / final_name
        if seeded_path.is_file():
            return seeded_path.resolve()
        return (checkpoint_root / final_name).resolve()
    return resolve_path(inject_seed_into_paths(config, seed)["checkpoints"]["final_path"])


def load_array(data_path, filename):
    path = data_path / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing dataset array: {path}")
    return np.load(path, mmap_mode="r")


def load_dataset(config):
    data_path = resolve_path(config["data"]["path"])
    k_max = config.get("training", {}).get("pushforward_k_max", 1)
    dataset = ARDataset(
        load_array(data_path, "all_temp_formation.npy"),
        load_array(data_path, "all_temp_frac.npy"),
        load_array(data_path, "all_pres_formation.npy"),
        load_array(data_path, "all_pres_frac.npy"),
        load_array(data_path, "all_action.npy"),
        load_array(data_path, "all_por_matrix.npy"),
        load_array(data_path, "all_por_frac.npy"),
        load_array(data_path, "all_perm_matrix.npy"),
        load_array(data_path, "all_perm_frac.npy"),
        k_max=k_max,
    )
    return dataset, data_path


def load_model(config, checkpoint_path, device, weight_key, *, state_normalization=None):
    model_type = config["model"]["type"]
    model = create_model(config["model"], model_type)
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False,
    )
    if not isinstance(checkpoint, dict) or weight_key not in checkpoint:
        raise KeyError(f"Checkpoint has no '{weight_key}' weights: {checkpoint_path}")
    check_state_normalization(checkpoint, state_normalization, checkpoint_path)
    state = checkpoint[weight_key]
    if "_metadata" in state:
        state = dict(state)
        del state["_metadata"]
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()
    return model, create_adapter(model_type)


def mask_wells(action):
    """Zero the well columns of the normalized rate field.

    action is (B, Z, Y, X) or (B, T, Z, Y, X).
    """
    if action.ndim == 4:
        for h_index, w_index in WELL_COORDS:
            action[:, 0:2, h_index, w_index] = 0.0
        return
    if action.ndim == 5:
        for h_index, w_index in WELL_COORDS:
            action[:, :, 0:2, h_index, w_index] = 0.0
        return
    raise ValueError(f"action must be 4D or 5D, got {tuple(action.shape)}")


def physical_scales(dataset, device):
    return torch.tensor(dataset.state_range, dtype=torch.float32, device=device)


def compute_metrics(prediction, target, scales):
    difference = prediction - target
    flat_diff = difference.flatten(start_dim=2)
    flat_target = target.flatten(start_dim=2)
    relative_l2 = torch.linalg.vector_norm(flat_diff, ord=2, dim=2) / (
        torch.linalg.vector_norm(flat_target, ord=2, dim=2)
    )
    # Drop each field's own spatial mean, then score the fluctuation.
    # A uniform bias cancels, so this is the spatial-pattern relative L2.
    pred_fluctuation = prediction - prediction.mean(dim=(2, 3, 4), keepdim=True)
    target_fluctuation = target - target.mean(dim=(2, 3, 4), keepdim=True)
    flat_fluctuation_diff = (pred_fluctuation - target_fluctuation).flatten(start_dim=2)
    flat_target_fluctuation = target_fluctuation.flatten(start_dim=2)
    target_fluctuation_norm = torch.linalg.vector_norm(
        flat_target_fluctuation, ord=2, dim=2,
    )
    fluctuation_error_norm = torch.linalg.vector_norm(flat_fluctuation_diff, ord=2, dim=2)
    # A spatially constant target has no pattern, so the ratio is undefined.
    relative_l2_mean_deducted = torch.where(
        target_fluctuation_norm > 0,
        fluctuation_error_norm / target_fluctuation_norm.clamp_min(
            torch.finfo(target_fluctuation_norm.dtype).tiny
        ),
        torch.full_like(fluctuation_error_norm, float("nan")),
    )
    rmse_normalized = torch.sqrt(difference.square().mean(dim=(2, 3, 4)))
    abs_error = difference.abs()
    abs_max = abs_error.amax(dim=(2, 3, 4))
    abs_min = abs_error.amin(dim=(2, 3, 4))
    return {
        "relative_l2": relative_l2,
        "relative_l2_mean_deducted": relative_l2_mean_deducted,
        "rmse_normalized": rmse_normalized,
        "rmse_physical": rmse_normalized * scales,
        "absolute_error_max_normalized": abs_max,
        "absolute_error_min_normalized": abs_min,
        "absolute_error_max_physical": abs_max * scales,
        "absolute_error_min_physical": abs_min * scales,
    }


def _indexed_tensor(array, indices):
    return torch.from_numpy(np.array(array[list(indices)], dtype=np.float32, copy=True))


def load_rollout_batch(dataset, indices, device):
    """Normalized states, actions, and static fields for one rollout batch.

    states: (B, T+1, C, Z, Y, X), actions: (B, T, Z, Y, X), static: (B, 4, Z, Y, X).
    Well cells are masked on the action before the autoregressive loop.
    """
    states = torch.stack(
        [
            (_indexed_tensor(dataset.temp_formation, indices) - dataset.temp_min)
            / dataset._temp_range,
            (_indexed_tensor(dataset.temp_frac, indices) - dataset.temp_min)
            / dataset._temp_range,
            (_indexed_tensor(dataset.pres_formation, indices) - dataset.pres_min)
            / dataset._pres_range,
            (_indexed_tensor(dataset.pres_frac, indices) - dataset.pres_min)
            / dataset._pres_range,
        ],
        dim=2,
    )
    actions = (
        _indexed_tensor(dataset.action, indices) - dataset.action_min
    ) / dataset._action_range
    mask_wells(actions)

    static = torch.stack(
        [
            (_indexed_tensor(dataset.por_matrix, indices) - dataset.por_min_matrix)
            / (dataset.por_max_matrix - dataset.por_min_matrix),
            (_indexed_tensor(dataset.por_frac, indices) - dataset.por_min_frac)
            / (dataset.por_max_frac - dataset.por_min_frac),
            (_indexed_tensor(dataset.perm_matrix, indices) - dataset.perm_min_matrix)
            / (dataset.perm_max_matrix - dataset.perm_min_matrix),
            (_indexed_tensor(dataset.perm_frac, indices) - dataset.perm_min_frac)
            / (dataset.perm_max_frac - dataset.perm_min_frac),
        ],
        dim=1,
    )
    return states.to(device), actions.to(device), static.to(device)


@torch.inference_mode()
def evaluate_checkpoint(model, adapter, dataset, trajectory_indices, batch_size, device):
    n_trajectories = len(trajectory_indices)
    n_timesteps = dataset.n_timesteps
    n_channels = len(CHANNEL_NAMES)
    metrics = {
        name: np.empty((n_trajectories, n_timesteps, n_channels), dtype=np.float32)
        for name in METRIC_NAMES
    }
    scales = physical_scales(dataset, device)

    started = time.perf_counter()
    for batch_start in range(0, n_trajectories, batch_size):
        batch_stop = min(batch_start + batch_size, n_trajectories)
        batch_indices = trajectory_indices[batch_start:batch_stop]
        states, actions, static = load_rollout_batch(dataset, batch_indices, device)
        state = states[:, 0]

        diverged = torch.zeros(state.shape[0], dtype=torch.bool, device=device)
        for timestep in range(n_timesteps):
            prediction = adapter.forward(
                model,
                adapter.build_model_input(state, actions[:, timestep], static),
            )
            target = states[:, timestep + 1]
            if not torch.isfinite(target).all():
                raise FloatingPointError(
                    f"Non-finite target at trajectories {batch_indices}, "
                    f"timestep={timestep}"
                )
            step_metrics = compute_metrics(prediction, target, scales)
            prediction_bad = ~torch.isfinite(prediction).flatten(1).all(dim=1)
            prediction_bad |= prediction.abs().amax(dim=(1, 2, 3, 4)) > DIVERGED_PREDICTION_ABS
            metric_bad = torch.zeros_like(prediction_bad)
            for name, values in step_metrics.items():
                if name == "relative_l2_mean_deducted":
                    # NaN here is a spatially constant target, not a failed rollout.
                    metric_bad |= torch.isinf(values).any(dim=1)
                else:
                    metric_bad |= ~torch.isfinite(values).all(dim=1)
            diverged |= prediction_bad | metric_bad
            for name, values in step_metrics.items():
                stored = values.clone()
                stored[diverged] = float("nan")
                metrics[name][batch_start:batch_stop, timestep] = stored.cpu().numpy()
            state = torch.where(
                diverged.view(-1, 1, 1, 1, 1),
                torch.zeros_like(prediction),
                prediction,
            )

        if bool(diverged.any()):
            diverged_ids = [
                int(batch_indices[index])
                for index in diverged.detach().cpu().nonzero(as_tuple=False).flatten().tolist()
            ]
            print(f"    diverged trajectories {diverged_ids}", flush=True)
        del states, actions, static, state, prediction, target
        elapsed = time.perf_counter() - started
        rate = elapsed / batch_stop
        remaining = rate * (n_trajectories - batch_stop)
        print(
            f"    completed {batch_stop}/{n_trajectories} trajectories "
            f"({elapsed:.0f}s elapsed, ~{remaining:.0f}s left)",
            flush=True,
        )
    return metrics


def save_metrics(output_path, metrics, config_path, config, checkpoint_paths,
                 seeds, trajectory_indices, data_path, n_parameters):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_timesteps = metrics["relative_l2"].shape[2]
    payload = dict(metrics)
    payload.update(
        {
            "seeds": np.asarray(seeds, dtype=np.int64),
            "trajectory_indices": np.asarray(trajectory_indices, dtype=np.int64),
            "rollout_timesteps": np.arange(n_timesteps, dtype=np.int64),
            "target_state_indices": np.arange(1, n_timesteps + 1, dtype=np.int64),
            "channel_names": np.asarray(CHANNEL_NAMES),
            "channel_units_physical": np.asarray(CHANNEL_UNITS_PHYSICAL),
            "config_path": np.asarray(str(config_path)),
            "data_path": np.asarray(str(data_path)),
            "checkpoint_paths": np.asarray([str(path) for path in checkpoint_paths]),
            "model_type": np.asarray(config["model"]["type"]),
            "n_parameters": np.asarray(n_parameters, dtype=np.int64),
            "relative_l2_definition": np.asarray(
                "||prediction-target||_2 / ||target||_2 over spatial axes"
            ),
            "relative_l2_mean_deducted_definition": np.asarray(
                "relative L2 after subtracting each field's own spatial mean "
                "from the prediction and from the target; NaN where the target "
                "is spatially constant"
            ),
            "rmse_normalized_definition": np.asarray(
                "sqrt(mean((prediction-target)^2)) over spatial axes"
            ),
            "physical_error_units": np.asarray(
                "Temperature errors are degC; pressure errors are kPa"
            ),
        }
    )
    temporary_path = output_path.with_name(f"{output_path.stem}.tmp.npz")
    np.savez_compressed(temporary_path, **payload)
    os.replace(temporary_path, output_path)


def release_device_memory(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate full autoregressive rollouts for one or more configs.",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=None,
        help="YAML paths or globs. Default: every top-level configs/*.yml.",
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS),
        help="Checkpoint seeds (default: 5 42 2026).",
    )
    parser.add_argument("--start-index", type=int, default=300)
    parser.add_argument("--end-index", type=int, default=399)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--output-root", type=str, default=str(DEFAULT_OUTPUT_ROOT),
    )
    parser.add_argument(
        "--checkpoint-root",
        type=str,
        default=None,
        help="Prefers <root>/seed<seed>/<basename(final_path)>.",
    )
    parser.add_argument(
        "--weight-key",
        type=str,
        choices=("ema_model", "model"),
        default="ema_model",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse per-seed npz files and skip configs whose metrics.npz exists.",
    )
    return parser.parse_args(argv)


def seed_metrics_path(output_path, seed):
    return output_path.parent / f"seed_{seed}.npz"


def save_seed_metrics(path, metrics, seed, checkpoint_path, n_parameters):
    payload = {name: np.asarray(values) for name, values in metrics.items()}
    payload["seed"] = np.asarray(seed, dtype=np.int64)
    payload["checkpoint_path"] = np.asarray(str(checkpoint_path))
    payload["n_parameters"] = np.asarray(n_parameters, dtype=np.int64)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.stem}.tmp.npz")
    np.savez_compressed(temporary_path, **payload)
    os.replace(temporary_path, path)


def load_seed_metrics(path):
    with np.load(path, allow_pickle=False) as archive:
        metrics = {name: np.asarray(archive[name]) for name in METRIC_NAMES}
        n_parameters = int(archive["n_parameters"]) if "n_parameters" in archive else None
    return metrics, n_parameters


def main(argv=None):
    args = parse_args(argv)
    if args.batch_size <= 0 or args.end_index < args.start_index:
        raise ValueError("Invalid --batch-size or trajectory index range")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError(f"--seeds contains duplicates: {args.seeds}")

    config_paths = expand_config_paths(args.configs)
    checkpoint_root = (
        resolve_path(args.checkpoint_root) if args.checkpoint_root else None
    )
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    output_root = resolve_path(args.output_root)
    trajectory_indices = list(range(args.start_index, args.end_index + 1))

    print(f"Device: {device}")
    print(f"Trajectories: {args.start_index}-{args.end_index}")
    print(f"Seeds: {args.seeds}")
    print(f"Configs: {len(config_paths)}")
    if checkpoint_root is not None:
        print(f"Checkpoint root: {checkpoint_root}")

    for config_number, config_path in enumerate(config_paths, start=1):
        config = read_config(config_path)
        output_name = config_path.stem
        checkpoint_paths = [
            resolve_checkpoint_path(config, seed, checkpoint_root)
            for seed in args.seeds
        ]
        missing = [path for path in checkpoint_paths if not path.is_file()]
        if missing:
            details = "\n".join(f"  {path}" for path in missing)
            raise FileNotFoundError(f"Missing checkpoints:\n{details}")

        output_path = output_root / output_name / "metrics.npz"
        if args.skip_existing and output_path.is_file():
            print(f"\n[{config_number}/{len(config_paths)}] {output_name} "
                  f"skipped (found {output_path})")
            continue

        print(f"\n[{config_number}/{len(config_paths)}] {output_name} "
              f"({config['model']['type']})")
        dataset, data_path = load_dataset(config)
        if args.end_index >= dataset.n_trajectories:
            raise IndexError(
                f"{config_path}: end index {args.end_index} outside "
                f"{dataset.n_trajectories} trajectories"
            )

        config_metrics = {
            name: np.empty(
                (len(args.seeds), len(trajectory_indices), dataset.n_timesteps,
                 len(CHANNEL_NAMES)),
                dtype=np.float32,
            )
            for name in METRIC_NAMES
        }
        n_parameters = None

        for seed_index, (seed, checkpoint_path) in enumerate(
            zip(args.seeds, checkpoint_paths)
        ):
            seed_path = seed_metrics_path(output_path, seed)
            if args.skip_existing and seed_path.is_file():
                print(f"  Seed {seed}: reusing {seed_path}", flush=True)
                seed_metrics, seed_parameters = load_seed_metrics(seed_path)
                if seed_parameters is not None:
                    n_parameters = seed_parameters
            else:
                print(f"  Seed {seed}: {checkpoint_path}", flush=True)
                model = None
                try:
                    model, adapter = load_model(
                        config, checkpoint_path, device, args.weight_key,
                    )
                    n_parameters = sum(
                        parameter.numel() for parameter in model.parameters()
                    )
                    seed_started = time.perf_counter()
                    seed_metrics = evaluate_checkpoint(
                        model, adapter, dataset, trajectory_indices,
                        args.batch_size, device,
                    )
                    print(
                        f"    seed {seed} finished in "
                        f"{time.perf_counter() - seed_started:.0f}s",
                        flush=True,
                    )
                    save_seed_metrics(
                        seed_path, seed_metrics, seed, checkpoint_path, n_parameters,
                    )
                finally:
                    del model
                    release_device_memory(device)
            for name in METRIC_NAMES:
                config_metrics[name][seed_index] = seed_metrics[name]

        if n_parameters is None:
            raise RuntimeError(f"{output_name}: parameter count was not recorded")
        save_metrics(
            output_path, config_metrics, config_path, config, checkpoint_paths,
            args.seeds, trajectory_indices, data_path, n_parameters,
        )
        print(f"  Saved {output_path} ({n_parameters:,} parameters)")
        del config_metrics
        del dataset
        release_device_memory(device)

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
