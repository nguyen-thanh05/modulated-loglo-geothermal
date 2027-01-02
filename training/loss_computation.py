from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from losses import H1Loss, LpLoss
from training.constants import N_PRODUCER_WELLS
from training.five_year_dataset import producer_flow
from training.physics import (
    compute_mbe_loss, compute_mean_pressure_loss, extract_physical_porosity,
    radial_binned_spectral_loss,
)
from training.utils import build_action_for_mbe
from util.five_year_schema import WELL_COUNT


@dataclass
class OneStepLoss:
    loss: torch.Tensor
    loss_mse: torch.Tensor
    loss_h1: torch.Tensor
    loss_mean_pressure: torch.Tensor
    loss_mbe: torch.Tensor
    loss_spectral: torch.Tensor
    spectral_bands: torch.Tensor
    loss_aux: torch.Tensor
    loss_aux_bhp: torch.Tensor
    loss_aux_energy: torch.Tensor
    loss_aux_surface_temperature: Optional[torch.Tensor] = None
    loss_aux_surface_enthalpy: Optional[torch.Tensor] = None


def surface_mse_totals(prediction, target, action):
    residual = prediction - target
    bhp, temperature, enthalpy = residual.split((WELL_COUNT, N_PRODUCER_WELLS, N_PRODUCER_WELLS), dim=-1)
    flowing = producer_flow(action)
    count = flowing.sum().to(residual.dtype)
    totals = torch.stack((bhp.square().sum(), torch.where(flowing, temperature, 0.).square().sum(),
                          torch.where(flowing, enthalpy, 0.).square().sum()))
    return totals, torch.stack((residual.new_tensor(bhp.numel()), count, count))


class LossComputer:
    def __init__(self, loss_config, *, state_min, state_range, surface_aux=False):
        self.cfg = loss_config
        self.surface_aux = surface_aux
        self.state_min = state_min
        self.state_range = state_range
        self.mse_fn = nn.MSELoss()
        self.h1_loss_fn = H1Loss(
            d=3,
            reduction='none',
            fix_x_bnd=True,
            fix_y_bnd=True,
            fix_z_bnd=True,
            measure=[0.25, 1., 0.5],
        ).abs
        self.l2_rel = LpLoss(d=3, p=2, reduction='mean', measure=[0.25, 1., 0.5])
        self._channel_weights = torch.tensor(loss_config.channel_weights)

    def calculate_weighted_mse_loss(self, pred, target):
        diff = (pred - target) ** 2
        weights = self._channel_weights.to(pred.device)
        return torch.mean(diff * weights.view(1, -1, 1, 1, 1))

    def calculate_weighted_h1_loss(self, pred, target):
        per_channel = self.h1_loss_fn(pred, target)
        weights = self._channel_weights.to(pred.device)
        return (per_channel * weights).mean()

    def compute_aux_components(
        self, predicted_aux, aux_target, include_aux=True,
    ):
        """Return (weighted_aux, bhp_mse, energy_mse).

        Unweighted BHP/energy are always computed when aux exists so logs
        can show a frozen-head baseline. The weighted term is zero unless
        include_aux is True and aux_weight > 0.
        """
        device = aux_target.device
        if predicted_aux is None:
            zero = torch.tensor(0.0, device=device)
            return zero, zero, zero
        loss_aux_bhp = self.mse_fn(predicted_aux[:, :9], aux_target[:, :9])
        loss_aux_energy = self.mse_fn(predicted_aux[:, 9:], aux_target[:, 9:])
        loss_aux = self.mse_fn(predicted_aux, aux_target)
        if include_aux and self.cfg.aux_weight > 0:
            return self.cfg.aux_weight * loss_aux, loss_aux_bhp, loss_aux_energy
        zero = torch.zeros((), device=device, dtype=loss_aux.dtype)
        return zero, loss_aux_bhp, loss_aux_energy

    def _compute_surface_aux(self, prediction, target, action, include_aux):
        totals, counts = surface_mse_totals(prediction, target, action)
        components = totals / counts.clamp_min(1)
        loss = self.cfg.aux_weight * components.mean() if include_aux else totals.new_zeros(())
        return loss, components

    def compute_one_step_loss(
        self, *, predicted_y, y_t, y_tp1, action_t, static,
        predicted_aux=None, aux_tp1=None, include_aux=True, predicted_previous=None,
    ):
        cfg = self.cfg
        device = predicted_y.device
        loss = torch.tensor(0.0, device=device)

        if cfg.use_mse:
            loss_mse = self.calculate_weighted_mse_loss(predicted_y, y_tp1)
            loss = loss + cfg.mse_weight * loss_mse
        else:
            loss_mse = torch.tensor(0.0, device=device)

        if cfg.use_h1:
            loss_h1 = self.calculate_weighted_h1_loss(predicted_y, y_tp1)
            loss = loss + cfg.h1_weight * loss_h1
        else:
            loss_h1 = torch.tensor(0.0, device=device)

        if cfg.use_mean_pressure and cfg.mean_pressure_weight > 0:
            loss_mean_pressure = compute_mean_pressure_loss(predicted_y, y_tp1)
            loss = loss + cfg.mean_pressure_weight * loss_mean_pressure
        else:
            loss_mean_pressure = torch.tensor(0.0, device=device)

        if cfg.use_mbe:
            phi_m, phi_frac = extract_physical_porosity(static)
            action_mbe = build_action_for_mbe(action_t)
            previous = y_t if predicted_previous is None else predicted_previous
            loss_mbe = cfg.mbe_weight * compute_mbe_loss(
                previous, predicted_y, y_t, y_tp1,
                action_mbe, phi_m, phi_frac,
                state_min=self.state_min, state_range=self.state_range)
            loss = loss + loss_mbe
        else:
            loss_mbe = torch.tensor(0.0, device=device)

        if cfg.use_spectral and cfg.spectral_weight > 0:
            loss_spectral, spectral_bands = radial_binned_spectral_loss(
                predicted_y, y_tp1, iLow=cfg.spectral_iLow, iHigh=cfg.spectral_iHigh)
            loss = loss + cfg.spectral_weight * loss_spectral
        else:
            loss_spectral = torch.tensor(0.0, device=device)
            spectral_bands = torch.zeros(3, device=device)

        surface_temperature = surface_enthalpy = None
        if self.surface_aux:
            loss_aux, components = self._compute_surface_aux(predicted_aux, aux_tp1, action_t, include_aux)
            loss_aux_bhp, surface_temperature, surface_enthalpy = components.unbind()
            loss_aux_energy = loss_aux.new_zeros(())
        else:
            if aux_tp1 is None:
                aux_tp1 = torch.zeros(predicted_y.shape[0], 16, device=device)
            loss_aux, loss_aux_bhp, loss_aux_energy = self.compute_aux_components(
                predicted_aux, aux_tp1, include_aux=include_aux)
        loss = loss + loss_aux

        return OneStepLoss(
            loss=loss,
            loss_mse=loss_mse,
            loss_h1=loss_h1,
            loss_mean_pressure=loss_mean_pressure,
            loss_mbe=loss_mbe,
            loss_spectral=loss_spectral,
            spectral_bands=spectral_bands,
            loss_aux=loss_aux,
            loss_aux_bhp=loss_aux_bhp,
            loss_aux_energy=loss_aux_energy,
            loss_aux_surface_temperature=surface_temperature,
            loss_aux_surface_enthalpy=surface_enthalpy,
        )

    def compute_pushforward_loss(
        self, *, y_pf, pred_pf, target_t, target_pf, action_t, static,
        predicted_aux=None, aux_target=None, include_aux=True,
    ):
        cfg = self.cfg
        device = pred_pf.device
        loss_pf = torch.tensor(0.0, device=device)

        if cfg.use_mse:
            loss_pf = loss_pf + cfg.mse_weight * self.calculate_weighted_mse_loss(
                pred_pf, target_pf)
        if cfg.use_h1:
            loss_pf = loss_pf + cfg.h1_weight * self.calculate_weighted_h1_loss(
                pred_pf, target_pf)
        if cfg.use_mean_pressure and cfg.mean_pressure_weight > 0:
            loss_pf = loss_pf + cfg.mean_pressure_weight * compute_mean_pressure_loss(
                pred_pf, target_pf)
        if cfg.use_mbe:
            phi_m_pf, phi_frac_pf = extract_physical_porosity(static)
            action_mbe_pf = build_action_for_mbe(action_t)
            loss_pf = loss_pf + cfg.mbe_weight * compute_mbe_loss(
                y_pf, pred_pf, target_t, target_pf,
                action_mbe_pf, phi_m_pf, phi_frac_pf,
                state_min=self.state_min, state_range=self.state_range)
        if cfg.use_spectral and cfg.spectral_weight > 0:
            loss_pf_spec, _ = radial_binned_spectral_loss(
                pred_pf, target_pf, iLow=cfg.spectral_iLow, iHigh=cfg.spectral_iHigh)
            loss_pf = loss_pf + cfg.spectral_weight * loss_pf_spec
        if predicted_aux is not None and aux_target is not None:
            if self.surface_aux:
                loss_aux, _ = self._compute_surface_aux(predicted_aux, aux_target, action_t, include_aux)
            else:
                loss_aux, _, _ = self.compute_aux_components(
                    predicted_aux, aux_target, include_aux=include_aux)
            loss_pf = loss_pf + loss_aux

        return loss_pf

    def l2_relative(self, pred, target):
        return self.l2_rel(pred, target)
