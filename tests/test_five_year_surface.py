import unittest

import numpy as np
import torch

from eval.rollout_5yr import aux_metrics
from training.constants import RATE_SLICE_Z, WELL_COORDS
from training.loss_computation import surface_mse_totals
from util.five_year_schema import AUX_WIDTH, GRID, WELL_COUNT
from util.pack_five_year import report_rows


class FiveYearSurfaceTests(unittest.TestCase):
    def test_only_flowing_surface_outputs_have_loss_and_gradients(self):
        action = torch.zeros(2, *GRID)
        i, j = WELL_COORDS[1]
        action[0, RATE_SLICE_Z, i, j] = -0.2
        i, j = WELL_COORDS[-1]
        action[1, RATE_SLICE_Z, i, j] = 0.3
        pred = torch.ones(2, AUX_WIDTH, requires_grad=True)
        target = torch.zeros_like(pred)
        target[0, 17] = -2
        totals, counts = surface_mse_totals(pred, target, action)
        torch.testing.assert_close(totals, torch.tensor([18., 1., 9.]))
        torch.testing.assert_close(counts, torch.tensor([18., 1., 1.]))
        totals.sum().backward()
        self.assertEqual(torch.count_nonzero(pred.grad[1, WELL_COUNT:]).item(), 0)
        self.assertEqual(torch.count_nonzero(pred.grad[0, WELL_COUNT:]).item(), 2)
        totals, counts = surface_mse_totals(pred, target, torch.zeros_like(action))
        torch.testing.assert_close(totals / counts.clamp_min(1), torch.tensor([1., 0., 0.]))

    def test_rollout_reports_shut_in_zeros_and_scores_flowing_enthalpy(self):
        prediction = np.ones((1, 2, AUX_WIDTH), dtype=np.float32)
        target = np.zeros_like(prediction)
        target[0, 1, 16] = -2
        flowing = np.zeros((1, 2, 7), dtype=bool)
        flowing[0, 1, 0] = True
        metrics = aux_metrics(prediction, target, flowing)
        self.assertTrue(np.all(metrics['pred_surface_enthalpy'][~flowing] == 0))
        self.assertTrue(np.isnan(metrics['surface_enthalpy_error'][~flowing]).all())
        self.assertEqual(metrics['surface_enthalpy_rmse_by_well'][0], 3)
        self.assertEqual(metrics['gt_surface_enthalpy'][0, 1, 0], -2)
        self.assertTrue(np.all(metrics['bhp_rmse_by_well'] == 1))

    def test_report_lookup_uses_step_ids_and_rejects_missing_reports(self):
        source = np.array([0, 3, 7, 14])
        np.testing.assert_array_equal(report_rows(source, np.array([0, 7, 14]), 'test'), [0, 2, 3])
        with self.assertRaises(ValueError):
            report_rows(source, np.array([0, 9]), 'test')
        with self.assertRaises(ValueError):
            report_rows(source, np.array([0, 21]), 'test')


if __name__ == '__main__':
    unittest.main()
