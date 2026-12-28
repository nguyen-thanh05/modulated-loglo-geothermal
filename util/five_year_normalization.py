"""Fit and load state normalization for the packed five-year dataset."""

import json

import numpy as np

from training.constants import CHANNEL_NAMES
from util.five_year_schema import GRID, INTERVALS, STATE_FILES, read_array, schedule_ids


STATE_NORMALIZATION_FILE = 'state_normalization.json'
STATE_UNITS = ('degC', 'degC', 'kPa', 'kPa')
STATE_MARGIN_FRACTION = 0.005


def fit_state_normalization(training_path, fit_rows, validation):
    channels = {}
    n_fit = int(fit_rows.sum())
    if not n_fit:
        raise ValueError('State normalization requires at least one fitting trajectory')
    rows = np.flatnonzero(fit_rows)
    for channel, filename, units in zip(CHANNEL_NAMES, STATE_FILES, STATE_UNITS):
        data = read_array(training_path / filename, (len(fit_rows), INTERVALS + 1, *GRID), np.float32)
        minimum, maximum = np.inf, -np.inf
        for row in rows:
            lo, hi = float(data[row].min()), float(data[row].max())
            if not (np.isfinite(lo) and np.isfinite(hi)):
                raise ValueError(f'Nonfinite state values in {filename}, training row {row}')
            minimum, maximum = min(minimum, lo), max(maximum, hi)
        channels[channel] = {'file': filename, 'units': units, 'min': minimum, 'max': maximum}
    return {
        'method': 'min_max',
        'normalize': '(value - min) / (max - min)',
        'fit_split': 'training',
        'fit_trajectories': n_fit,
        'fit_report_indices_inclusive': [0, INTERVALS],
        'excluded_validation_schedules': list(validation),
        'channels': channels,
    }


def load_state_bounds(root, manifest):
    """Read the fit and pad each channel by a fraction of its own span."""
    path = root / STATE_NORMALIZATION_FILE
    validation = manifest['validation_schedules']
    schedules = schedule_ids(manifest['splits']['training']['samples'])
    fit_rows = ~np.isin(schedules, validation)
    try:
        text = path.read_text(encoding='utf-8')
    except FileNotFoundError:
        stats = fit_state_normalization(root / 'training', fit_rows, validation)
    else:
        stats = json.loads(text)
    if (stats.get('method') != 'min_max' or stats.get('fit_split') != 'training'
            or stats.get('fit_trajectories') != int(fit_rows.sum())
            or stats.get('fit_report_indices_inclusive') != [0, INTERVALS]
            or stats.get('excluded_validation_schedules') != validation):
        raise ValueError(f'{path} does not match the five-year fitting split')

    minimum, maximum = [], []
    for channel, filename, units in zip(CHANNEL_NAMES, STATE_FILES, STATE_UNITS):
        entry = stats.get('channels', {}).get(channel, {})
        if entry.get('file') != filename or entry.get('units') != units:
            raise ValueError(f'{path} has invalid file or units for {channel}')
        lo, hi = entry.get('min'), entry.get('max')
        if (not isinstance(lo, (int, float)) or not isinstance(hi, (int, float))
                or not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo):
            raise ValueError(f'{path} has invalid bounds for {channel}')
        margin = (hi - lo) * STATE_MARGIN_FRACTION
        minimum.append(lo - margin)
        maximum.append(hi + margin)
    return {'min': tuple(minimum), 'max': tuple(maximum)}
