import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from training.constants import N_PRODUCER_WELLS, RATE_SLICE_Z, WELL_COORDS
from training.five_year_dataset import FiveYearDataset, FiveYearValidation
from training.logging_utils import validate_five_year
from training.loss_computation import LossComputer
from training.trainer import Trainer
from util.five_year_schema import AUX_WIDTH, GRID, INTERVALS, PACK_FORMAT


class StepAdapter:
    def build_model_input(self, state, action, static):
        return state, action

    def forward(self, model, model_input):
        return model(*model_input)


class WeightedStepper(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = torch.nn.Parameter(torch.tensor([1.5, 1.1, 1.2, 1.3, 1.4]))
        self.calls = []

    def forward(self, state, action):
        index = action[:, 0, 0, 0].long()
        self.calls.append((self.training, torch.is_grad_enabled(), index.tolist()))
        return state * self.weights[index].reshape(-1, 1, 1, 1, 1)


class WeeklyTrajectory(FiveYearDataset):
    def __init__(self):
        self.n_timesteps = INTERVALS
        self.k_max = 2
        self.validation_indices = [0]
        self.aux_mean = torch.zeros(AUX_WIDTH)
        self.aux_std = torch.ones(AUX_WIDTH)

    def state_window(self, rows, steps):
        weeks = torch.as_tensor(np.arange(INTERVALS + 1)[steps], dtype=torch.float32)
        return weeks.reshape(-1, 1, 1, 1, 1).expand(-1, 4, *GRID)

    def action_window(self, rows, steps):
        weeks = np.arange(INTERVALS)[steps]
        rates = torch.tensor(weeks + 1, dtype=torch.float32)
        actions = rates.reshape(-1, 1, 1, 1).expand(-1, *GRID).clone()
        for action, week in zip(actions, np.atleast_1d(weeks)):
            i, j = WELL_COORDS[week % N_PRODUCER_WELLS]
            action[RATE_SLICE_Z, i, j] = -1
        return actions[0] if rates.ndim == 0 else actions

    def _static_at(self, idx):
        return torch.zeros(4, *GRID)

    def _aux_at(self, idx, step):
        return torch.full((AUX_WIDTH,), float(step))


def mse_loss_computer(*, surface_aux=False):
    config = SimpleNamespace(channel_weights=[1.] * 4, use_mse=True, mse_weight=1., use_h1=False,
                             use_mean_pressure=False, use_mbe=False, use_spectral=False, aux_weight=0.)
    return LossComputer(config, state_min=(0.,) * 4, state_range=(1.,) * 4, surface_aux=surface_aux)


class FiveYearRolloutTests(unittest.TestCase):
    def test_training_windows_keep_every_start_and_stop_at_the_last_report(self):
        dataset = WeeklyTrajectory()
        for start in (0, 256, 257, 258, 259):
            sample_start = patch('training.five_year_dataset.np.random.randint', return_value=start)
            with self.subTest(start=start), sample_start as sample:
                history, _, valid, states, actions, _, aux, length = dataset[0]
                sample.assert_called_once_with(INTERVALS)
                self.assertEqual(length, min(4, INTERVALS - start))
                steps = torch.arange(start + 1, start + length + 1, dtype=torch.float32)
                self.assertEqual(states[0, 0, 0, 0, 0].item(), start)
                torch.testing.assert_close(states[1:length + 1, 0, 0, 0, 0], steps)
                torch.testing.assert_close(actions[:length, 0, 0, 0], steps)
                torch.testing.assert_close(aux[:length, 0], steps)
                self.assertFalse(states[length + 1:].any())
                self.assertFalse(actions[length:].any())
                self.assertEqual(valid.tolist(), [start >= 2, start >= 1])
                if start >= 2:
                    self.assertEqual(history[0, 0, 0, 0, 0].item(), start - 2)

    def test_sequential_backward_matches_reference_for_mixed_lengths(self):
        lengths = torch.tensor([4, 1, 3, 2])
        valid_k = torch.tensor([[True, True], [False, True], [True, True], [False, False]])
        states = torch.full((4, 5, 4, 2, 2, 2), 2.)
        actions = torch.arange(1, 5, dtype=torch.float32).view(1, 4, 1, 1, 1).expand(4, 4, 2, 2, 2)
        history = torch.full((4, 2, 4, 2, 2, 2), 3.)
        action_history = torch.zeros(4, 2, 2, 2, 2)
        batch = history, action_history, valid_k, states, actions, states[:, 0], torch.zeros(4, 4, 16), lengths
        for fourth_only in (False, True):
            with self.subTest(fourth_only=fourth_only):
                trainer = Trainer.__new__(Trainer)
                trainer.device = torch.device('cpu')
                trainer.global_step = 5000
                trainer._aux_enabled = True
                trainer.cfg = SimpleNamespace(data=SimpleNamespace(format=PACK_FORMAT), training=SimpleNamespace(
                    pushforward_k_max=2, pushforward_k_step_interval=5000, use_pushforward=True,
                    noise_probability=0., grad_clip_norm=10000., warmup_steps=10000,
                ))
                trainer.model = WeightedStepper()
                trainer.adapter = StepAdapter()
                trainer.loss_computer = mse_loss_computer()
                trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.01)
                trainer.scheduler = torch.optim.lr_scheduler.LambdaLR(trainer.optimizer, lambda _: 1.)
                weights = trainer.model.weights.detach().clone().requires_grad_()

                def reference(rows, initial):
                    losses = []
                    for row in rows:
                        value = initial
                        for step in range(1, int(lengths[row]) + 1):
                            value = value * weights[step]
                            losses.append((value - 2).square() * (not fourth_only or step == 4))
                    return torch.stack(losses).mean()

                expected_direct = reference(range(4), 2.)
                expected_pf = reference((0, 2), 3. * weights[0].detach().square())
                gradient, = torch.autograd.grad(expected_direct + expected_pf, weights)
                original_loss = trainer.loss_computer.compute_one_step_loss

                def final_only(**kwargs):
                    loss = original_loss(**kwargs)
                    return replace(loss, loss=loss.loss * (kwargs['action_t'][0, 0, 0, 0] == 4))

                loss_fn = final_only if fourth_only else original_loss
                with patch.object(trainer.loss_computer, 'compute_one_step_loss', side_effect=loss_fn):
                    direct, _, pushforward, _, _ = trainer._training_step(batch, pushforward_k=2)

                torch.testing.assert_close(direct.loss, expected_direct.detach())
                torch.testing.assert_close(pushforward, expected_pf.detach())
                torch.testing.assert_close(trainer.model.weights.grad, gradient)
                torch.testing.assert_close(trainer.model.weights, weights - 0.01 * gradient)
                self.assertEqual(trainer.model.calls, [
                    (True, True, [1, 1, 1, 1]), (True, True, [2, 2, 2]),
                    (True, True, [3, 3]), (True, True, [4]),
                    (False, False, [0, 0]), (False, False, [0, 0]),
                    (True, True, [1, 1]), (True, True, [2, 2]), (True, True, [3, 3]), (True, True, [4]),
                ])

    def test_validation_images_use_the_fourth_forecast_and_flow_mask(self):
        class SurfaceStepper(torch.nn.Module):
            def forward(self, state, action):
                rate = action[:, 0, 0, 0]
                return state + rate.reshape(-1, 1, 1, 1, 1), rate[:, None].expand(-1, AUX_WIDTH)

        dataset = WeeklyTrajectory()
        model = SurfaceStepper()
        adapter = StepAdapter()
        loss_computer = mse_loss_computer(surface_aux=True)
        device = torch.device('cpu')
        with patch('training.five_year_dataset.VALIDATION_WEEKS', (1, 260)):
            scalar_loader = DataLoader(FiveYearValidation(dataset), batch_size=2)
            plot_loader = DataLoader(FiveYearValidation(dataset, steps=4), batch_size=2)
            base = validate_five_year(model, scalar_loader, adapter, loss_computer, device)
            field_plot = patch('training.logging_utils._field_validation_images', return_value={'Val_Image/T_form': 'field'})
            aux_plot = patch('training.logging_utils._surface_validation_image', return_value='aux')
            with field_plot as field, aux_plot as aux:
                plotted = validate_five_year(model, scalar_loader, adapter, loss_computer, device, plot_loader=plot_loader)

        self.assertEqual(plotted, {**base, 'Val_Image/T_form': 'field', 'Val_Image/Aux': 'aux'})
        target, prediction = field.call_args.args
        torch.testing.assert_close(target, torch.full_like(target, 4.))
        torch.testing.assert_close(prediction, torch.full_like(prediction, 10.))
        prediction, target, flowing, _ = aux.call_args.args
        torch.testing.assert_close(prediction[:, 0], torch.tensor([4., 260.]))
        torch.testing.assert_close(target[:, 0], torch.tensor([4., 260.]))
        self.assertEqual(flowing.nonzero().tolist(), [[0, 3], [1, 0]])


if __name__ == '__main__':
    unittest.main()
