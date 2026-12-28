import torch
import torch.nn.functional as F


beta = 8.8e-4       # thermal expansion coefficient [1/°C]
c_f = 7e-7           # fluid compressibility [1/kPa]
c_w = 4.5e-7         # rock compressibility [1/kPa]
c_t = c_f + c_w      # total compressibility


def extract_physical_porosity(static):
    phi_m = static[:, 0] * (0.07 - 0.03) + 0.03
    phi_frac = static[:, 1] * (0.008 - 0.002) + 0.002
    return phi_m, phi_frac


def compute_mbe_rhs(action_normalized, action_max=5000.0, rho_sc=1000.0, dt=7.0):
    physical_action = action_normalized * action_max
    total_rate = physical_action[:, 0, 5, :, :].sum(dim=(1, 2))
    return total_rate * rho_sc * dt


def compute_mbe_lhs(y_t, y_tp1, phi_m, phi_frac, *,
                    state_min, state_range,
                    V=1000.0,
                    rho_ref=1000.11, P_ref=100.0, T_ref=25.0,
                    state_clip=(-0.5, 1.5),
                    exp_clip=(-20.0, 20.0)):
    t_m_min, t_f_min, p_m_min, p_f_min = state_min
    t_m_range, t_f_range, p_m_range, p_f_range = state_range

    y_t_density = y_t.clamp(*state_clip)

    T_m = y_t_density[:, 0] * t_m_range + t_m_min
    T_f = y_t_density[:, 1] * t_f_range + t_f_min
    P_m = y_t_density[:, 2] * p_m_range + p_m_min
    P_f = y_t_density[:, 3] * p_f_range + p_f_min

    exp_m = (c_f * (P_m - P_ref) - beta * (T_m - T_ref)).clamp(*exp_clip)
    exp_f = (c_f * (P_f - P_ref) - beta * (T_f - T_ref)).clamp(*exp_clip)

    rho_m = rho_ref * torch.exp(exp_m)
    rho_f = rho_ref * torch.exp(exp_f)

    dP_m = (y_tp1[:, 2] - y_t[:, 2]) * p_m_range
    dP_f = (y_tp1[:, 3] - y_t[:, 3]) * p_f_range
    dT_m = (y_tp1[:, 0] - y_t[:, 0]) * t_m_range
    dT_f = (y_tp1[:, 1] - y_t[:, 1]) * t_f_range

    accum = torch.sum(
        rho_m * phi_m * (c_t * dP_m - beta * dT_m) * V +
        rho_f * phi_frac * (c_t * dP_f - beta * dT_f) * V,
        dim=(1, 2, 3),
    )
    return accum


def compute_mbe_penalty(y_t, y_tp1, action_normalized, phi_m, phi_frac, *,
                        state_min, state_range, char_mass=1e7, huber_beta=1.0,
                        reduction="mean"):
    """Return the raw Smooth L1 penalty for the normalized MBE residual."""
    lhs = compute_mbe_lhs(y_t, y_tp1, phi_m, phi_frac,
                          state_min=state_min, state_range=state_range)
    rhs = compute_mbe_rhs(action_normalized)
    residual = (lhs - rhs) / char_mass
    return F.smooth_l1_loss(
        residual,
        torch.zeros_like(residual),
        beta=huber_beta,
        reduction=reduction,
    )


def compute_mbe_loss(y_t, y_tp1, target_t, target_tp1,
                     action_normalized, phi_m, phi_frac, *,
                     state_min, state_range, char_mass=1e7, huber_beta=1.0):
    """Penalize per-sample MBE error beyond the true transition's penalty."""
    pred_penalty = compute_mbe_penalty(
        y_t, y_tp1, action_normalized, phi_m, phi_frac,
        state_min=state_min, state_range=state_range,
        char_mass=char_mass, huber_beta=huber_beta,
        reduction="none",
    )

    with torch.no_grad():
        target_penalty = compute_mbe_penalty(
            target_t, target_tp1, action_normalized, phi_m, phi_frac,
            state_min=state_min, state_range=state_range,
            char_mass=char_mass, huber_beta=huber_beta,
            reduction="none",
        )

    return F.relu(pred_penalty - target_penalty).mean()


def add_adaptive_noise(y, alpha=(0.0025, 0.0025, 0.025, 0.025), eps=1e-8):
    mu = y.mean(dim=(2, 3, 4), keepdim=True)
    sigma = torch.sqrt(((y - mu) ** 2).mean(dim=(2, 3, 4), keepdim=True) + eps)
    N = torch.randn_like(y)
    alpha_t = torch.tensor(alpha, device=y.device, dtype=y.dtype).view(1, -1, 1, 1, 1)
    return y + alpha_t * sigma * N


def compute_mean_pressure_loss(pred, target):
    """MSE of spatial means on pressure channels (P_form, P_frac).

    pred/target are normalized (B, 4, X, Y, Z). A uniform pressure offset
    of size δ yields loss δ², matching the pressure part of voxel MSE.
    """
    pred_p = pred[:, 2:4]
    tgt_p = target[:, 2:4]
    mean_err = pred_p.mean(dim=(-3, -2, -1)) - tgt_p.mean(dim=(-3, -2, -1))
    return (mean_err ** 2).mean()


def radial_binned_spectral_loss(preds, target, iLow=2, iHigh=10):
    B, C, D, H, W = target.shape
    device = target.device

    err_fft = torch.fft.fftn(preds - target, dim=[2, 3, 4])
    power = err_fft.real ** 2 + err_fft.imag ** 2

    dh, hh, wh = D // 2, H // 2, W // 2
    power_h = power[:, :, :dh, :hh, :wh]

    kd = torch.arange(dh, device=device, dtype=torch.float32)
    kh = torch.arange(hh, device=device, dtype=torch.float32)
    kw = torch.arange(wh, device=device, dtype=torch.float32)
    KD, KH, KW = torch.meshgrid(kd, kh, kw, indexing="ij")
    radii = (KD ** 2 + KH ** 2 + KW ** 2).sqrt().floor().long()
    max_radius = int(radii.max())
    radii_flat = radii.reshape(-1)

    power_flat = power_h.reshape(B, C, -1)
    binned = torch.zeros(B, C, max_radius + 1, device=device)
    binned.index_add_(2, radii_flat, power_flat)

    nrm = D * H * W
    spectral_err = torch.sqrt(binned.mean(dim=0)) / nrm

    iLow = min(iLow, max_radius + 1)
    iHigh = min(iHigh, max_radius + 1)

    band_list = []
    for lo, hi in [(0, iLow), (iLow, iHigh), (iHigh, max_radius + 1)]:
        if hi > lo:
            band_list.append(spectral_err[:, lo:hi].mean(dim=1))
        else:
            band_list.append(torch.zeros(C, device=device))

    band_losses = torch.stack(band_list, dim=1)
    per_band = band_losses.mean(dim=0)
    return per_band[1:3].sum(), per_band
