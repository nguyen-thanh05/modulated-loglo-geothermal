import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from training.physics import compute_mbe_lhs
from util.five_year_normalization import (
    STATE_MARGIN_FRACTION, STATE_NORMALIZATION_FILE, fit_state_normalization, load_state_bounds,
)
from util.five_year_schema import INTERVALS, STATE_FILES


class FiveYearNormalizationTests(unittest.TestCase):
    def test_fit_uses_training_only_and_pads_each_channel(self):
        manifest = {
            'validation_schedules': [2],
            'splits': {'training': {'samples': ['sched_001_frac_001_mat_001_p0',
                                                'sched_002_frac_002_mat_002_p0']}},
        }
        raw_min = np.array([25., 20., 500., 600.])
        raw_max = np.array([170., 180., 80000., 90000.])
        with TemporaryDirectory() as temp, patch('util.five_year_normalization.GRID', (1, 1, 1)):
            root = Path(temp)
            training = root / 'training'
            training.mkdir()
            for name, lo, hi in zip(STATE_FILES, raw_min, raw_max):
                values = np.empty((2, INTERVALS + 1, 1, 1, 1), dtype=np.float32)
                values[0, :, 0, 0, 0] = np.linspace(lo, hi, INTERVALS + 1)
                values[1] = -1000
                np.save(training / name, values)

            fallback = load_state_bounds(root, manifest)
            stats = fit_state_normalization(training, np.array([True, False]), [2])
            path = root / STATE_NORMALIZATION_FILE
            path.write_text(json.dumps(stats), encoding='utf-8')
            bounds = load_state_bounds(root, manifest)
            self.assertEqual(bounds, fallback)
            margin = (raw_max - raw_min) * STATE_MARGIN_FRACTION
            np.testing.assert_allclose(bounds['min'], raw_min - margin)
            np.testing.assert_allclose(bounds['max'], raw_max + margin)

            stats['fit_trajectories'] = 2
            path.write_text(json.dumps(stats), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'fitting split'):
                load_state_bounds(root, manifest)

    def test_mass_balance_is_invariant_to_channel_normalization(self):
        start = torch.tensor([120., 145., 20000., 25000.], dtype=torch.float64).view(1, 4, 1, 1, 1)
        end = torch.tensor([119., 146., 20500., 24800.], dtype=torch.float64).view_as(start)
        matrix_porosity = torch.full((1, 1, 1, 1), 0.05, dtype=start.dtype)
        fracture_porosity = torch.full_like(matrix_porosity, 0.005)
        results = []
        for minimum, spans in (((20., 20., 1300., 1300.), (165., 165., 68700., 68700.)),
                               ((25., 22., 370., 140.), (145., 158., 83500., 85700.))):
            offset = start.new_tensor(minimum).view_as(start)
            scale = start.new_tensor(spans).view_as(start)
            results.append(compute_mbe_lhs(
                (start - offset) / scale, (end - offset) / scale, matrix_porosity, fracture_porosity,
                state_min=minimum, state_range=spans,
            ))
        torch.testing.assert_close(*results)
