"""Evaluate a packed five-year LOGLO-FNO checkpoint on the official test split."""

import argparse
import os
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.rollout import (
    CHANNEL_UNITS_PHYSICAL, METRIC_NAMES, compute_metrics, load_model, physical_scales,
    read_config, resolve_checkpoint_path, resolve_path,
)
from training.constants import CHANNEL_NAMES, N_PRODUCER_WELLS
from training.five_year_dataset import FiveYearDataset, producer_flow
from training.model_adapters import split_model_output
from util.five_year_schema import AUX_WIDTH, CMG_WELLS, PACK_FORMAT, SURFACE_MODEL, WELL_COUNT


WINDOW_WEEKS = 16
DIVERGED_PREDICTION_ABS = 1e4


def aux_metrics(prediction, target, flowing):
    bhp = slice(WELL_COUNT)
    temperature = slice(WELL_COUNT, WELL_COUNT + N_PRODUCER_WELLS)
    enthalpy = slice(WELL_COUNT + N_PRODUCER_WELLS, AUX_WIDTH)
    out = {'producer_flowing': flowing}
    for name, channels, units in (('bhp', bhp, 'kPa'),
                                   ('surface_temperature', temperature, 'degC'),
                                   ('surface_enthalpy', enthalpy, 'J/kg')):
        simulated = target[..., channels]
        predicted = prediction[..., channels]
        error = predicted - simulated
        if name != 'bhp':
            predicted = np.where(flowing, predicted, 0.)
            error = np.where(flowing, error, np.nan)
        valid = np.isfinite(error)
        count = valid.sum(axis=(0, 1))
        squared_error = np.square(np.where(valid, error, 0.), dtype=np.float64).sum(axis=(0, 1))
        mean_square = np.divide(squared_error, count, out=np.full(count.shape, np.nan), where=count > 0)
        out[f'pred_{name}'] = predicted
        out[f'gt_{name}'] = simulated
        out[f'{name}_error'] = error
        out[f'{name}_rmse_by_well'] = np.sqrt(mean_square)
        out[f'{name}_units'] = np.asarray(units)
    return out


@torch.inference_mode()
def evaluate(model, adapter, dataset, indices, batch_size, device):
    n_steps = dataset.n_timesteps
    field_shape = (len(indices), n_steps, len(CHANNEL_NAMES))
    results = {name: np.empty(field_shape, dtype=np.float32) for name in METRIC_NAMES}
    divergence_week = np.zeros(len(indices), dtype=np.int32)
    scales = physical_scales(dataset, device)
    if dataset.surface_aux:
        predictions = np.empty((len(indices), n_steps, AUX_WIDTH), dtype=np.float32)
        flowing = np.empty((len(indices), n_steps, N_PRODUCER_WELLS), dtype=bool)
        aux_mean, aux_std = dataset.aux_mean.to(device), dataset.aux_std.to(device)

    for start_row in range(0, len(indices), batch_size):
        stop_row = min(start_row + batch_size, len(indices))
        batch = slice(start_row, stop_row)
        rows = indices[batch]
        state = dataset.state_window(rows, 0).to(device)
        static = torch.stack([dataset._static_at(row) for row in rows]).to(device)
        first_bad_week = torch.zeros(len(rows), dtype=torch.int32, device=device)
        for start in range(0, n_steps, WINDOW_WEEKS):
            stop = min(start + WINDOW_WEEKS, n_steps)
            targets = dataset.state_window(rows, slice(start + 1, stop + 1)).to(device)
            actions = dataset.action_window(rows, slice(start, stop)).to(device)
            if not torch.isfinite(targets).all():
                raise ValueError(f'Nonfinite targets for test rows {rows}, weeks {start + 1}–{stop}')
            if dataset.surface_aux:
                flowing[batch, start:stop] = producer_flow(actions).cpu().numpy()

            for window_index, step in enumerate(range(start, stop)):
                action = actions[:, window_index]
                target = targets[:, window_index]
                prediction, aux = split_model_output(adapter.forward(
                    model, adapter.build_model_input(state, action, static),
                ))
                valid = torch.isfinite(prediction).flatten(1).all(dim=1)
                valid &= prediction.abs().flatten(1).amax(dim=1) <= DIVERGED_PREDICTION_ABS
                first_bad_week.masked_fill_(~valid & (first_bad_week == 0), step + 1)
                active = first_bad_week == 0
                state = torch.where(active[:, None, None, None, None], prediction, state)
                for name, values in compute_metrics(state, target, scales).items():
                    results[name][batch, step] = values.masked_fill(~active[:, None], torch.nan).cpu().numpy()
                if dataset.surface_aux:
                    physical = aux * aux_std + aux_mean
                    valid_aux = active[:, None] & torch.isfinite(physical)
                    predictions[batch, step] = physical.masked_fill(~valid_aux, torch.nan).cpu().numpy()
        divergence_week[batch] = first_bad_week.cpu().numpy()
        print(f'Completed {stop_row}/{len(indices)} test trajectories', flush=True)

    results['divergence_week'] = divergence_week
    if dataset.surface_aux:
        results.update(aux_metrics(predictions, dataset.well_targets[indices, 1:], flowing))
        results.update(bhp_wells=np.asarray(CMG_WELLS), producer_wells=np.asarray(CMG_WELLS[:N_PRODUCER_WELLS]))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--seed', type=int, default=42)
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument('--checkpoint', help='Specific checkpoint file')
    checkpoint.add_argument('--checkpoint-root', help='Directory containing seed-specific final checkpoints')
    parser.add_argument('--weight-key', choices=('ema_model', 'model'), default='ema_model')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--start-index', type=int, default=0, help='First test row, inclusive')
    parser.add_argument('--end-index', type=int, help='Last test row, inclusive. Defaults to the last row.')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output-root', default='evaluation_results/five_year')
    args = parser.parse_args(argv)

    cfg_path = resolve_path(args.config)
    config = read_config(cfg_path)
    model_type = config['model']['type']
    if config['data'].get('format') != PACK_FORMAT or model_type not in ('modulated_loglo', SURFACE_MODEL):
        parser.error('Use a packed five-year Modulated LOGLO-FNO config')
    data_path = resolve_path(config['data']['path'])
    dataset = FiveYearDataset(data_path, 'testing', surface_aux=model_type == SURFACE_MODEL)
    end = len(dataset) - 1 if args.end_index is None else args.end_index
    if args.batch_size <= 0 or not 0 <= args.start_index <= end < len(dataset):
        parser.error(f'Batch size must be positive and test rows must be within 0–{len(dataset) - 1}')
    indices = list(range(args.start_index, end + 1))
    device = torch.device(args.device)
    checkpoint_path = (resolve_path(args.checkpoint) if args.checkpoint else
                       resolve_checkpoint_path(config, args.seed, resolve_path(args.checkpoint_root)
                                               if args.checkpoint_root else None))
    model, adapter = load_model(
        config, checkpoint_path, device, args.weight_key, state_normalization=dataset.state_normalization,
    )
    metrics = evaluate(model, adapter, dataset, indices, args.batch_size, device)
    metrics.update(
        sample_ids=dataset.sample_ids[indices], trajectory_indices=np.asarray(indices),
        rollout_timesteps=np.arange(dataset.n_timesteps), target_state_indices=np.arange(1, dataset.n_timesteps + 1),
        elapsed_days=dataset.elapsed_days[1:], date_yyyymmdd=dataset.dates[1:], sr3_report_steps=dataset.report_steps[indices, 1:],
        channel_names=np.asarray(CHANNEL_NAMES), channel_units_physical=np.asarray(CHANNEL_UNITS_PHYSICAL),
        state_normalization_min=np.asarray(dataset.state_min), state_normalization_max=np.asarray(dataset.state_max),
        model_type=np.asarray(model_type), seed=np.asarray(args.seed), data_path=np.asarray(str(data_path)),
        config_path=np.asarray(str(cfg_path)), checkpoint_path=np.asarray(str(checkpoint_path)),
        weight_key=np.asarray(args.weight_key),
    )
    destination = resolve_path(args.output_root) / cfg_path.stem / f'seed{args.seed}' / 'metrics.npz'
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(f'.{destination.stem}-{uuid4().hex}.npz')
    np.savez_compressed(temp, **metrics)
    os.replace(temp, destination)
    print(f'Saved {destination}')


if __name__ == '__main__':
    main()
