import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb

from training.constants import CHANNEL_NAMES, N_PRODUCER_WELLS, WELL_COORDS
from training.five_year_dataset import ROLLOUT_STEPS, producer_flow
from training.loss_computation import surface_mse_totals
from training.model_adapters import split_model_output
from training.physics import compute_mean_pressure_loss
from util.five_year_schema import PACK_FORMAT, WELL_COUNT


class TrainingLogger:
    def __init__(self, run_config):
        self.cfg = run_config

    @property
    def writer(self):
        return self.cfg.logging.writer

    def setup(self, *, model, wandb_run_id):
        if not self.writer:
            return wandb_run_id

        model_type = self.cfg.model.type
        run_tag = self.cfg.logging.run_tag
        run_name = f"{model_type}{run_tag}-hetero-seed{self.cfg.seed}"
        init_kwargs = dict(
            project=self.cfg.logging.wandb_project or 'heterogeneous',
            entity=self.cfg.logging.wandb_entity,
            name=run_name,
            config=self.cfg.raw,
            tags=[model_type, 'hetero'],
            group=model_type,
        )
        if wandb_run_id is not None:
            init_kwargs['id'] = wandb_run_id
            init_kwargs['resume'] = 'must'
        wandb.init(**init_kwargs)

        if wandb_run_id is None:
            wandb.config.update({"seed": self.cfg.seed})
            if self.cfg.logging.watch_model:
                wandb.watch(model, log="all", log_freq=self.cfg.logging.watch_freq)
        return wandb.run.id

    def log_training_scalars(self, *, one_step_loss, loss_l2_rel,
                             total_loss, loss_pf, k, lr, global_step):
        values = {
            'Loss/MSE': one_step_loss.loss_mse.item(),
            'Loss/H1': one_step_loss.loss_h1.item(),
            'Loss/MeanPressure': one_step_loss.loss_mean_pressure.item(),
            'Loss/L2_Rel': loss_l2_rel.item(),
            'Loss/MBE': one_step_loss.loss_mbe.item(),
            'Loss/Spectral_Low': one_step_loss.spectral_bands[0].item(),
            'Loss/Spectral_Mid': one_step_loss.spectral_bands[1].item(),
            'Loss/Spectral_High': one_step_loss.spectral_bands[2].item(),
            'Loss/Total': total_loss.item(),
            'Loss/Pushforward': loss_pf.item(),
            'Training/k': k,
            'Training/lr': lr,
        }
        if one_step_loss.loss_aux_surface_temperature is not None:
            values['Loss/Aux'] = one_step_loss.loss_aux.item()
            values['Loss/Aux_BHP'] = one_step_loss.loss_aux_bhp.item()
            values['Loss/Aux_SurfaceTemperature'] = one_step_loss.loss_aux_surface_temperature.item()
            values['Loss/Aux_SurfaceEnthalpy'] = one_step_loss.loss_aux_surface_enthalpy.item()
        elif self.cfg.data.format != PACK_FORMAT:
            values['Loss/Aux'] = one_step_loss.loss_aux.item()
            values['Loss/Aux_BHP'] = one_step_loss.loss_aux_bhp.item()
            values['Loss/Aux_Energy'] = one_step_loss.loss_aux_energy.item()
        wandb.log(values, step=global_step)

    def run_validation(self, *, model, test_loader, adapter,
                       loss_computer, device, global_step, plot_loader=None):
        if self.cfg.data.format == PACK_FORMAT:
            values = validate_five_year(
                model, test_loader, adapter, loss_computer, device,
                plot_loader=plot_loader,
            )
            wandb.log(values, step=global_step)
            return
        model.eval()
        with torch.no_grad():
            _, _, _, val_y_t, val_y_tp1, val_act_t, val_static, _, val_aux_tp1 = next(
                iter(test_loader))
            val_static = val_static.to(device)
            val_y_t = val_y_t.to(device)
            val_y_tp1 = val_y_tp1.to(device)
            val_act_t = val_act_t.to(device)
            val_aux_tp1 = val_aux_tp1.to(device)

            for well in WELL_COORDS:
                val_act_t[:, 0:2, well[0], well[1]] = 0.

            val_input = adapter.build_model_input(val_y_t, val_act_t, val_static)
            val_pred, val_pred_aux = split_model_output(
                adapter.forward(model, val_input))

            loss_mse_val = loss_computer.mse_fn(val_pred, val_y_tp1)
            loss_h1_val = loss_computer.calculate_weighted_h1_loss(val_pred, val_y_tp1)
            loss_mean_pressure_val = compute_mean_pressure_loss(val_pred, val_y_tp1)
            loss_l2_rel_val = loss_computer.l2_relative(val_pred, val_y_tp1)
            _, loss_aux_bhp_val, loss_aux_energy_val = (
                loss_computer.compute_aux_components(val_pred_aux, val_aux_tp1)
            )
            loss_aux_val = (
                loss_computer.mse_fn(val_pred_aux, val_aux_tp1)
                if val_pred_aux is not None
                else torch.tensor(0.0, device=device)
            )

            val_log = {
                'Val_Loss/MSE': loss_mse_val.item(),
                'Val_Loss/H1': loss_h1_val.item(),
                'Val_Loss/MeanPressure': loss_mean_pressure_val.item(),
                'Val_Loss/L2_Rel': loss_l2_rel_val.item(),
                'Val_Loss/Aux': loss_aux_val.item(),
                'Val_Loss/Aux_BHP': loss_aux_bhp_val.item(),
                'Val_Loss/Aux_Energy': loss_aux_energy_val.item(),
            }

            if self.cfg.logging.log_validation_plots:
                val_log.update(_field_validation_images(val_y_tp1[0], val_pred[0]))

            wandb.log(val_log, step=global_step)

    def log_final_artifact(self, final_path):
        if not self.writer:
            return
        try:
            art = wandb.Artifact(
                f"{self.cfg.model.type}{self.cfg.logging.run_tag}-hetero-final",
                type="model",
            )
            art.add_file(final_path)
            wandb.log_artifact(art)
        except Exception as e:
            print(f"[WARNING] Final artifact upload failed: {e}")

    def finish(self, exit_code=None):
        if not self.writer:
            return
        if exit_code is None:
            wandb.finish()
        else:
            wandb.finish(exit_code=exit_code)


def _field_validation_images(target, prediction, *, state_min=None, state_range=None, caption=None):
    depth = min(10, target.shape[1] - 1)
    target = target[:, depth].cpu().numpy()
    prediction = prediction[:, depth].cpu().numpy()
    units = ('°C', '°C', 'kPa', 'kPa') if state_min is not None else ('',) * 4
    if state_min is not None:
        offset = np.asarray(state_min)[:, None, None]
        scale = np.asarray(state_range)[:, None, None]
        target = target * scale + offset
        prediction = prediction * scale + offset

    images = {}
    for channel, truth, forecast, unit in zip(CHANNEL_NAMES, target, prediction, units):
        error = forecast - truth
        finite_error = error[np.isfinite(error)]
        vmax = np.abs(finite_error).max(initial=0.) or 1.
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout='constrained')
        try:
            values = np.concatenate((truth[np.isfinite(truth)], forecast[np.isfinite(forecast)]))
            color_limits = {'vmin': values.min(), 'vmax': values.max()} if values.size else {}
            field_image = axes[0].imshow(truth, **color_limits)
            axes[1].imshow(forecast, **color_limits)
            error_image = axes[2].imshow(error, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
            for axis, title in zip(axes, (f'Simulator {channel}', f'Predicted {channel}', 'Prediction error')):
                axis.set_title(title)
                axis.axis('off')
            fig.colorbar(field_image, ax=axes[:2], label=unit, shrink=.85)
            fig.colorbar(error_image, ax=axes[2], label=unit, shrink=.85)
            images[f'Val_Image/{channel}'] = wandb.Image(fig, caption=caption)
        finally:
            plt.close(fig)
    return images


def _surface_validation_image(prediction, target, flowing, dataset):
    prediction = prediction * dataset.aux_std + dataset.aux_mean
    target = target * dataset.aux_std + dataset.aux_mean
    group_sizes = (WELL_COUNT, N_PRODUCER_WELLS, N_PRODUCER_WELLS)
    groups = zip(prediction.split(group_sizes, dim=1), target.split(group_sizes, dim=1),
                 ('Bottom-hole pressure', 'Producer surface temperature', 'Producer surface enthalpy'),
                 ('MPa', '°C', 'kJ/kg'), (1e-3, 1., 1e-3))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout='constrained')
    try:
        for index, (axis, (pred, true, title, unit, factor)) in enumerate(zip(axes, groups)):
            valid = torch.isfinite(pred) & torch.isfinite(true)
            if index:
                valid &= flowing
            axis.set(title=title, xlabel=f'Simulator ({unit})', ylabel=f'Predicted ({unit})')
            if not valid.any():
                axis.text(.5, .5, 'No valid well outputs', ha='center', va='center', transform=axis.transAxes)
                continue
            x, y = true[valid].numpy() * factor, pred[valid].numpy() * factor
            low, high = min(x.min(), y.min()), max(x.max(), y.max())
            padding = .04 * max(high - low, abs(high) * .01, 1e-3)
            limits = (low - padding, high + padding)
            axis.plot(limits, limits, color='gray', linestyle='--', linewidth=1)
            axis.scatter(x, y, s=7, alpha=.3, color='#176f8c', edgecolors='none')
            axis.set(xlim=limits, ylim=limits, aspect='equal')
            rmse = np.sqrt(np.mean((x - y) ** 2))
            axis.text(.04, .96, f'RMSE {rmse:.3g} {unit}', transform=axis.transAxes, va='top')
        return wandb.Image(fig, caption=f'Validation wells at t+{ROLLOUT_STEPS}. '
                                        'Surface quantities use flowing producers.')
    finally:
        plt.close(fig)


@torch.no_grad()
def validate_five_year(model, loader, adapter, loss_computer, device, *, plot_loader=None):
    model.eval()
    field_total = torch.zeros(4, device=device)
    aux_total = torch.zeros(3, device=device)
    aux_count = torch.zeros(3, device=device)
    samples = 0
    for batch in loader:
        state, target, action, static, aux_target = (tensor.to(device) for tensor in batch)
        field, aux = split_model_output(adapter.forward(model, adapter.build_model_input(state, action, static)))
        losses = torch.stack((loss_computer.mse_fn(field, target),
                              loss_computer.calculate_weighted_h1_loss(field, target),
                              compute_mean_pressure_loss(field, target),
                              loss_computer.l2_relative(field, target)))
        field_total += losses * len(state)
        samples += len(state)
        if aux is not None:
            totals, counts = surface_mse_totals(aux, aux_target, action)
            aux_total += totals
            aux_count += counts
    result = dict(zip(('MSE', 'H1', 'MeanPressure', 'L2_Rel'), (field_total / samples).tolist()))
    if loss_computer.surface_aux:
        components = aux_total / aux_count.clamp_min(1)
        result.update(zip(('Aux_BHP', 'Aux_SurfaceTemperature', 'Aux_SurfaceEnthalpy'), components.tolist()))
        result['Aux'] = components.mean().item()
    values = {f'Val_Loss/{name}': value for name, value in result.items()}
    if plot_loader is not None:
        values.update(_five_year_rollout_images(model, plot_loader, adapter, loss_computer, device))
    return values


def _five_year_rollout_images(model, loader, adapter, loss_computer, device):
    images = {}
    aux_examples = []
    for index, batch in enumerate(loader):
        if not loss_computer.surface_aux:
            batch = (tensor[:1] for tensor in batch)
        state, target, actions, static, aux_target = (tensor.to(device) for tensor in batch)
        for action in actions.unbind(dim=1):
            state, aux = split_model_output(adapter.forward(
                model, adapter.build_model_input(state, action, static),
            ))
        if index == 0:
            images = _field_validation_images(
                target[0], state[0], state_min=loss_computer.state_min,
                state_range=loss_computer.state_range, caption=f'Validation rollout at t+{ROLLOUT_STEPS}',
            )
        if aux is None:
            break
        aux_examples.append((aux.cpu(), aux_target.cpu(), producer_flow(actions[:, -1]).cpu()))
    if aux_examples:
        aux_prediction, aux_target, flowing = (torch.cat(values) for values in zip(*aux_examples))
        images['Val_Image/Aux'] = _surface_validation_image(
            aux_prediction, aux_target, flowing, loader.dataset.dataset,
        )
    return images
