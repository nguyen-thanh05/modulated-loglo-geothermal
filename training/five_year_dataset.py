import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from training.constants import N_PRODUCER_WELLS, RATE_SLICE_Z, WELL_COORDS
from training.dataset import ARDataset
from util.five_year_normalization import load_state_bounds
from util.five_year_schema import (
    AUX_FILE, AUX_WIDTH, GRID, INTERVALS, PACK_FORMAT, STATE_FILES, STATIC_FILES,
    SURFACE_GROUPS, VALIDATION_WEEKS, WELL_COUNT, read_array, schedule_ids, validation_schedules,
)


PRODUCER_I, PRODUCER_J = zip(*WELL_COORDS[:N_PRODUCER_WELLS])
ROLLOUT_STEPS = 4


def producer_flow(action):
    return action[..., RATE_SLICE_Z, PRODUCER_I, PRODUCER_J] < 0


def _pad_end(window, length):
    if len(window) == length:
        return window
    return torch.cat((window, window.new_zeros((length - len(window), *window.shape[1:]))))


class FiveYearDataset(ARDataset):
    def __init__(self, root, split, *, k_max=0, surface_aux=False):
        root = Path(root)
        if split not in ('training', 'testing'):
            raise ValueError(f'Invalid five-year split {split!r}')
        manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
        if (manifest['format'] != PACK_FORMAT or tuple(manifest['grid_shape']) != GRID
                or manifest['grid_order'] != ['K', 'I', 'J'] or manifest['intervals'] != INTERVALS):
            raise ValueError(f'{root} is not a compatible {PACK_FORMAT} dataset')

        path = root / split
        self.sample_ids = read_array(path / 'sample_ids.npy')
        ids = manifest['splits'][split]['samples']
        if self.sample_ids.dtype.kind != 'U' or not np.array_equal(self.sample_ids, ids):
            raise ValueError(f'{path} sample IDs do not match the pack manifest')
        n_samples = len(ids)
        self.elapsed_days = read_array(root / 'elapsed_days.npy', (INTERVALS + 1,), np.int32)
        self.dates = read_array(root / 'date_yyyymmdd.npy', self.elapsed_days.shape, np.int32)
        self.report_steps = read_array(path / 'sr3_report_step.npy', (n_samples, INTERVALS + 1), np.int32)
        if not np.array_equal(self.elapsed_days, 7 * np.arange(INTERVALS + 1)):
            raise ValueError(f'{root} does not contain the expected weekly reports')
        states = [read_array(path / name, (n_samples, INTERVALS + 1, *GRID), np.float32)
                  for name in STATE_FILES]
        action = read_array(path / 'all_action.npy', (n_samples, INTERVALS, *GRID), np.float32)
        statics = [read_array(path / name, (n_samples, *GRID), np.float32) for name in STATIC_FILES]
        super().__init__(*states, action, *statics, k_max=k_max)
        self.state_normalization = load_state_bounds(root, manifest)
        self.state_min = self.state_normalization['min']
        self.state_max = self.state_normalization['max']
        self.n_timesteps = action.shape[1]
        self.surface_aux = surface_aux
        if surface_aux:
            self.well_targets = read_array(path / AUX_FILE, (n_samples, INTERVALS + 1, AUX_WIDTH), np.float32)
            scales = manifest['surface_aux_normalization']
            counts = (WELL_COUNT, N_PRODUCER_WELLS, N_PRODUCER_WELLS)
            self.aux_mean = torch.tensor([scales[name]['mean'] for name in SURFACE_GROUPS], dtype=torch.float32)
            self.aux_std = torch.tensor([scales[name]['std'] for name in SURFACE_GROUPS], dtype=torch.float32)
            if not (torch.isfinite(self.aux_mean).all() and torch.isfinite(self.aux_std).all()
                    and (self.aux_std > 0).all()):
                raise ValueError(f'{root} has invalid surface auxiliary scales')
            self.aux_mean = self.aux_mean.repeat_interleave(torch.tensor(counts))
            self.aux_std = self.aux_std.repeat_interleave(torch.tensor(counts))
        if split == 'training':
            # Reproduce the original split even if every fitting run from a schedule was removed.
            excluded = manifest.get('training_temperature_qc', {}).get('removed_runs', [])
            original_ids = ids + [run['sample_id'] for run in excluded]
            val_schedules = validation_schedules(original_ids)
            if not np.array_equal(val_schedules, manifest['validation_schedules']):
                raise ValueError(f'{root} validation schedules do not match the packed training IDs')
            val_mask = np.isin(schedule_ids(self.sample_ids), val_schedules)
            self.train_indices = np.flatnonzero(~val_mask).tolist()
            self.validation_indices = np.flatnonzero(val_mask).tolist()

    def state_window(self, rows, steps):
        """Read one bounded window of normalized states, with channels before the grid axes."""
        fields = (self.temp_formation, self.temp_frac, self.pres_formation, self.pres_frac)
        return torch.stack([
            self._to_tensor(field[rows, steps]).sub_(offset).div_(scale)
            for field, offset, scale in zip(fields, self.state_min, self.state_range)
        ], dim=-4)

    def _state_at(self, idx, step):
        return self.state_window(idx, step)

    def action_window(self, rows, steps):
        return self._to_tensor(self.action[rows, steps]).div_(self._action_range)

    def _aux_at(self, idx, step):
        if not self.surface_aux:
            return super()._aux_at(idx, step)
        return (self._to_tensor(self.well_targets[idx, step]) - self.aux_mean) / self.aux_std

    def __getitem__(self, idx):
        step = np.random.randint(self.n_timesteps)
        start = max(0, step - self.k_max)
        stop = min(step + ROLLOUT_STEPS, self.n_timesteps)
        states = self.state_window(idx, slice(start, stop + 1))
        actions = self.action_window(idx, slice(start, stop))
        history_length = step - start
        pad = self.k_max - history_length
        history = states[:history_length]
        action_history = actions[:history_length]
        if pad:
            history = torch.cat((states.new_zeros((pad, *states.shape[1:])), history))
            action_history = torch.cat((actions.new_zeros((pad, *actions.shape[1:])), action_history))
        valid_k = torch.arange(self.k_max) >= pad
        aux_targets = torch.stack([self._aux_at(idx, week) for week in range(step + 1, stop + 1)])
        return (history, action_history, valid_k,
                _pad_end(states[history_length:], ROLLOUT_STEPS + 1),
                _pad_end(actions[history_length:], ROLLOUT_STEPS),
                self._static_at(idx), _pad_end(aux_targets, ROLLOUT_STEPS), stop - step)


class FiveYearValidation(Dataset):
    def __init__(self, dataset, *, steps=1):
        self.dataset = dataset
        self.steps = steps

    def __len__(self):
        return len(self.dataset.validation_indices) * len(VALIDATION_WEEKS)

    def __getitem__(self, index):
        row, week = divmod(index, len(VALIDATION_WEEKS))
        row = self.dataset.validation_indices[row]
        week = VALIDATION_WEEKS[week]
        start = min(week - 1, self.dataset.n_timesteps - self.steps)
        stop = start + self.steps
        state, target = self.dataset.state_window(row, [start, stop])
        action_steps = start if self.steps == 1 else slice(start, stop)
        return (state, target, self.dataset.action_window(row, action_steps),
                self.dataset._static_at(row), self.dataset._aux_at(row, stop))
