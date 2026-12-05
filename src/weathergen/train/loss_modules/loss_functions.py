# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import os
import math
import random

import numpy as np
import torch
import torch.nn.functional as F

stat_loss_fcts = ["stats", "kernel_crps"]  # Names of loss functions that need std computed

# ---------------------------------------------------------------------------
# Debug-plot configuration for the *_reshape_varweighted Haar losses.
# Central switchboard so the scattered per-function DEBUG_* constants don't
# each need editing. Set HAAR_DEBUG_ENABLE=True to turn plots on. Plots are
# produced for any stream whose name is in HAAR_DEBUG_STREAMS.
# ---------------------------------------------------------------------------
HAAR_DEBUG_ENABLE = False
HAAR_DEBUG_STREAMS = {"MEPS", "ERA5"}
HAAR_DEBUG_OUT_DIR = "/capstor/scratch/cscs/clussana/debug_run/"
HAAR_DEBUG_EVERY_N = 10  # plot every Nth counted call (per stream)


def _haar_debug_on(stream_name: str) -> bool:
    """True if debug plotting should run for this stream."""
    return HAAR_DEBUG_ENABLE and stream_name in HAAR_DEBUG_STREAMS


def gaussian(x, mu=0.0, std_dev=1.0):
    # unnormalized Gaussian where maximum is one
    return torch.exp(-0.5 * (x - mu) * (x - mu) / (std_dev * std_dev))


def normalized_gaussian(x, mu=0.0, std_dev=1.0):
    return (1 / (std_dev * np.sqrt(2.0 * np.pi))) * torch.exp(
        -0.5 * (x - mu) * (x - mu) / (std_dev * std_dev)
    )


def erf(x, mu=0.0, std_dev=1.0):
    c1 = torch.sqrt(torch.tensor(0.5 * np.pi))
    c2 = torch.sqrt(1.0 / torch.tensor(std_dev * std_dev))
    c3 = torch.sqrt(torch.tensor(2.0))
    val = c1 * (1.0 / c2 - std_dev * torch.special.erf((mu - x) / (c3 * std_dev)))
    return val


def gaussian_crps(target, ens, mu, stddev):
    # see Eq. A2 in S. Rasp and S. Lerch. Neural networks for postprocessing ensemble weather
    # forecasts. Monthly Weather Review, 146(11):3885 – 3900, 2018.
    c1 = np.sqrt(1.0 / np.pi)
    t1 = 2.0 * erf((target - mu) / stddev) - 1.0
    t2 = 2.0 * normalized_gaussian((target - mu) / stddev)
    val = stddev * ((target - mu) / stddev * t1 + t2 - c1)
    return torch.mean(val)  # + torch.mean( torch.sqrt( stddev) )


def stats(target, ens, mu, stddev):
    diff = gaussian(target, mu, stddev) - 1.0
    return torch.mean(diff * diff) + torch.mean(torch.sqrt(stddev))


def stats_normalized(target, ens, mu, stddev):
    a = normalized_gaussian(target, mu, stddev)
    max = 1 / (np.sqrt(2 * np.pi) * stddev)
    d = a - max
    return torch.mean(d * d) + torch.mean(torch.sqrt(stddev))


def stats_normalized_erf(target, ens, mu, stddev):
    delta = -torch.abs(target - mu)
    d = 0.5 + torch.special.erf(delta / (np.sqrt(2.0) * stddev))
    return torch.mean(d * d)  # + torch.mean( torch.sqrt( stddev) )


def mse_ens(target, ens, mu, stddev):
    mse_loss = torch.nn.functional.mse_loss
    return torch.stack([mse_loss(target, mem) for mem in ens], 0).mean()

def crps_kernel_pointwise(
    target: torch.Tensor,
    preds: torch.Tensor,
    fair: bool = True,
) -> torch.Tensor:
    """
    Per-point ensemble kernel CRPS (no weighting, no reduction).

        CRPS(x_1..x_E ; y) = (1/E) sum_i |x_i - y|
                             - c_E * sum_{i<j} |x_i - x_j|

    with c_E = 1/(E(E-1)) for the fair estimator (unbiased for finite
    ensembles, Ferro 2014) or 1/E^2 for the classical one. This matches the
    pair-summation convention of the pre-existing kernel_crps implementation.

    Params:
        target : tensor of arbitrary shape T
        preds  : tensor of shape (E, *T) — ensemble dim first
        fair   : use the fair (unbiased) spread normalization

    Returns:
        per-point CRPS of shape T (same dtype/device as inputs after upcast
        by the caller; this function does not change dtype)
    """
    ens_size = preds.shape[0]
    assert ens_size > 1, "Ensemble size has to be greater than 1 for kernel CRPS."

    # skill term: mean_i |x_i - y|
    skill = torch.mean(torch.abs(preds - target.unsqueeze(0)), dim=0)

    # spread term: sum over unordered member pairs, looped to bound memory
    c_e = 1.0 / (ens_size * (ens_size - 1)) if fair else 1.0 / (ens_size**2)
    spread = torch.zeros_like(skill)
    for i in range(ens_size - 1):
        spread = spread + torch.sum(
            torch.abs(preds[i].unsqueeze(0) - preds[i + 1 :]), dim=0
        )

    return skill - c_e * spread

def kernel_crps(
    targets,
    preds,
    weights_channels: torch.Tensor | None,
    weights_points: torch.Tensor | None,
    fair: bool = True,
):
    """
    Compute kernel CRPS in physical space.

    Params:
        targets          : ( num_data_points , num_channels )
        preds            : ( ens_size , num_data_points , num_channels )
        weights_channels : ( num_channels, ) or None
        weights_points   : ( num_data_points, ) or None
        fair             : fair (unbiased) spread normalization

    Returns:
        loss     : scalar — overall weighted CRPS
        loss_chs : (C,) per-channel CRPS (location-weighted, not channel-weighted)
    """
    ens_size = preds.shape[0]
    assert ens_size > 1, "Ensemble size has to be greater than 1 for kernel CRPS."
    assert preds.dim() == 3, "if data has batch dimension, adapt kernel_crps"

    # replace NaN (in target) by 0 in both tensors: NaN points contribute 0
    mask_nan = ~torch.isnan(targets)
    targets = torch.where(mask_nan, targets, 0)
    preds = torch.where(mask_nan, preds, 0)  # (N,C) mask broadcasts over (E,N,C)

    kcrps_pts_chs = crps_kernel_pointwise(
        targets.to(torch.float32), preds.to(torch.float32), fair=fair
    )  # (N, C)

    # apply point weighting
    if weights_points is not None:
        kcrps_pts_chs = kcrps_pts_chs * weights_points.unsqueeze(-1)

    # per-channel CRPS, then channel weighting
    kcrps_chs = kcrps_pts_chs.mean(0)
    if weights_channels is not None:
        kcrps_chs = kcrps_chs * weights_channels

    return torch.mean(kcrps_chs), kcrps_chs

def kernel_crps_OLD(
    targets,
    preds,
    weights_channels: torch.Tensor | None,
    weights_points: torch.Tensor | None,
    fair=True,
):
    """
    Compute kernel CRPS

    Params:
    target : shape ( num_data_points , num_channels )
    pred : shape ( ens_dim , num_data_points , num_channels)
    weights_channels : shape = (num_channels,)
    weights_points : shape = (num_data_points)

    Returns:
    loss: scalar - overall weighted CRPS
    loss_chs: [C] - per-channel CRPS (location-weighted, not channel-weighted)
    """

    ens_size = preds.shape[0]
    assert ens_size > 1, "Ensemble size has to be greater than 1 for kernel CRPS."
    assert len(preds.shape) == 3, "if data has batch dimension, remove unsqueeze() below"

    # replace NaN by 0
    mask_nan = ~torch.isnan(targets)
    targets = torch.where(mask_nan, targets, 0)
    preds = torch.where(mask_nan, preds, 0)

    # permute to enable/simply broadcasting and contractions below
    preds = preds.permute([2, 1, 0]).unsqueeze(0).to(torch.float32)
    targets = targets.permute([1, 0]).unsqueeze(0).to(torch.float32)

    mae = torch.mean(torch.abs(targets[..., None] - preds), dim=-1)

    ens_n = -1.0 / (ens_size * (ens_size - 1)) if fair else -1.0 / (ens_size**2)
    abs = torch.abs
    ens_var = torch.zeros(size=preds.shape[:-1], device=preds.device)
    # loop to reduce memory usage
    for i in range(ens_size):
        ens_var += torch.sum(ens_n * abs(preds[..., i].unsqueeze(-1) - preds[..., i + 1 :]), dim=-1)

    kcrps_locs_chs = mae + ens_var

    # apply point weighting
    if weights_points is not None:
        kcrps_locs_chs = kcrps_locs_chs * weights_points
    # apply channel weighting
    kcrps_chs = torch.mean(torch.mean(kcrps_locs_chs, 0), -1)
    if weights_channels is not None:
        kcrps_chs = kcrps_chs * weights_channels

    return torch.mean(kcrps_chs), kcrps_chs


def lp_loss(
    target: torch.Tensor,
    pred: torch.Tensor,
    p_norm: int,
    with_p_root: bool = False,
    with_mean: bool = True,
    weights_channels: torch.Tensor | None = None,
    weights_points: torch.Tensor | None = None,
):
    """
    This function computes the Lp-norm for any arbitrary integer p < inf.
    By default, the Lp-norm is normalized by the number of samples (i.e. with_mean=True).
    * For example: p=1 corresponds to MAE; p=2 corresponds to MSE.
    The samples are weighted by location if weights_points is not None.
    The norm can optionally be normalised by the pth root.
    * For example: p=2 and with_p_root=True corresponds to RMSE.
    The mean across all channels can optionally be weighted by channel weights.

    The function implements:

    loss = Mean_{channels}  ( weight_channels *
                                ( Mean_{data_pts}(|(target - pred)|**p * weights_points)
                                ) ** (1/p)
                            )

    Geometrically,

        ------------------------     -
        |                      |    |  |
        |                      |    |  |
        |                      |    |  |
        |     target - pred    | x  |wp|
        |                      |    |  |
        |                      |    |  |
        |                      |    |  |
        ------------------------     -
                    x
        ------------------------
        |          wc          |
        ------------------------

    where wp = weights_points and wc = weights_channels and "x" denotes row/col-wise multiplication.

    The computations are:
    1. weight the rows of |(target - pred)|**p by wp = weights_points (if given)
    2. take the mean over the row
    3. weight the collapsed cols by wc = weights_channels (if given)
    4. take the mean over the channel-weighted cols

    Params:
        target : tensor of shape ( num_data_points , num_channels )
        pred : tensor of shape ( ens_dim , num_data_points , num_channels)
        p_norm : integer defining the p the type of the norm
        with_mean : boolean defining whether the norm is summed or averaged
        with_p_root : boolean defining whether the p-th root of the norm is returned
        weights_channels (optional): tensor of shape = (num_channels,)
        weights_points (optional): tensor of shape = (num_data_points)

    Return:
        loss : (weighted) scalar loss (e.g. for gradient computation)
        loss_chs : losses per channel (if given with location weighting but no channel weighting)
    """

    assert type(p_norm) is int, "Only integer p supported for p-norm loss"

    mask_nan = ~torch.isnan(target)
    pred = pred[0] if pred.shape[0] == 0 else pred.mean(0)

    diff = torch.where(mask_nan, target, 0) - torch.where(mask_nan, pred, 0)
#    if not torch.isfinite(diff).all() or diff.abs().max() > 1e4:
#            import torch.distributed as _d
#            _r = _d.get_rank() if _d.is_initialized() else 0
#            print(f"NANDBG[{_r}] LOSS diff: max|diff|={diff.abs().max().item():.3e} "
#                  f"finite={torch.isfinite(diff).all().item()} "
#                  f"max|pred|={pred.abs().max().item():.3e} "
#                  f"max|tgt|={target[mask_nan].abs().max().item() if mask_nan.any() else 0:.3e}", flush=True)
    # NaN-safe p-power. torch.pow(|x|, p) has a singular / ill-defined gradient at
    # x == 0 (PowBackward0 returns NaN when an element is an EXACT match, e.g. on
    # the first step when a zero-initialised head makes pred == target). An exact
    # match must contribute ZERO gradient, not NaN. For even integer p we can use
    # plain multiplication, whose gradient is finite everywhere; for odd p we keep
    # the sign via |x|. This avoids torch.pow entirely for the common p_norm in {1,2}.
    if p_norm == 1:
        diff_p = torch.abs(diff)
    elif p_norm == 2:
        diff_p = diff * diff
    else:
        # general integer p: repeated multiplication of |x|, finite gradient at 0.
        a = torch.abs(diff)
        diff_p = a
        for _ in range(p_norm - 1):
            diff_p = diff_p * a
    if weights_points is not None:
        diff_p = (diff_p.transpose(1, 0) * weights_points).transpose(1, 0)
    loss_chs = diff_p.mean(0) if with_mean else diff_p.sum(0)
    loss_chs = torch.pow(loss_chs, 1.0 / p_norm) if with_p_root else loss_chs
    loss = torch.mean(loss_chs * weights_channels if weights_channels is not None else loss_chs)
    return loss, loss_chs


def mse(
    target: torch.Tensor,
    pred: torch.Tensor,
    weights_channels: torch.Tensor | None,
    weights_points: torch.Tensor | None,
):
    """
    Computes the mean squared error (mse).
    See lp_loss function above for a detailed explanation of arguments.
    """
    return lp_loss(
        target=target,
        pred=pred,
        p_norm=2,
        with_p_root=False,
        with_mean=True,
        weights_channels=weights_channels,
        weights_points=weights_points,
    )


def rss(
    target: torch.Tensor,
    pred: torch.Tensor,
    weights_channels: torch.Tensor | None,
    weights_points: torch.Tensor | None,
):
    """
    Computes the residual sum of squares (rss).
    See lp_loss function above for a detailed explanation of arguments.
    """
    return lp_loss(
        target=target,
        pred=pred,
        p_norm=2,
        with_p_root=False,
        with_mean=False,
        weights_channels=weights_channels,
        weights_points=weights_points,
    )


def rmse(
    target: torch.Tensor,
    pred: torch.Tensor,
    weights_channels: torch.Tensor | None,
    weights_points: torch.Tensor | None,
):
    """
    Computes the root mean squared error (rmse).
    See lp_loss function above for a detailed explanation of arguments.
    """
    return lp_loss(
        target=target,
        pred=pred,
        p_norm=2,
        with_p_root=True,
        with_mean=True,
        weights_channels=weights_channels,
        weights_points=weights_points,
    )


def mae(
    target: torch.Tensor,
    pred: torch.Tensor,
    weights_channels: torch.Tensor | None,
    weights_points: torch.Tensor | None,
):
    """
    Computes the mean absolute error (mae).
    See lp_loss function above for a detailed explanation of arguments.
    """
    return lp_loss(
        target=target,
        pred=pred,
        p_norm=1,
        with_p_root=False,
        with_mean=True,
        weights_channels=weights_channels,
        weights_points=weights_points,
    )


def cosine_latitude(target_coords, min_value=1e-3, max_value=1.0):
    latitudes_radian = target_coords[:, 0] * np.pi / 180
    return (max_value - min_value) * torch.cos(latitudes_radian) + min_value


def gamma_decay(num_forecast_steps, gamma):
    fsteps = np.arange(num_forecast_steps)
    weights = gamma**fsteps
    return weights * (len(fsteps) / np.sum(weights))


def student_teacher_softmax(student_patches, teacher_patches, student_temp):
    """
    Cross-entropy between softmax outputs of the teacher and student networks.
    student_patches: (B, N, D) tensor
    teacher_patches: (B, N, D) tensor
    student_temp: float
    """
    loss = torch.sum(
        teacher_patches * F.log_softmax(student_patches / student_temp, dim=-1), dim=-1
    )
    loss = torch.mean(loss, dim=-1)
    return -loss.mean()


def softmax(t, s, temp):
    return torch.sum(t * F.log_softmax(s / temp, dim=-1), dim=-1)


def masked_student_teacher_patch_softmax(
    student_patches_masked,
    teacher_patches_masked,
    student_masks,
    teacher_masks,
    student_temp,
    n_masked_patches=None,
    masks_weight=None,
):
    """
    Cross-entropy between softmax outputs of the teacher and student networks.
    student_patches_masked,
    teacher_patches_masked,
    student_masks_flat,
    student_temp,
    n_masked_patches=None,
    masks_weight=None,
    """
    mask = torch.logical_and(teacher_masks, torch.logical_not(student_masks))
    loss = softmax(teacher_patches_masked[mask], student_patches_masked[mask], student_temp)
    if masks_weight is None:
        masks_weight = (
            (1 / student_masks.sum(-1).clamp(min=1.0))
            .unsqueeze(-1)
            .expand_as(student_masks)  # [student_masks_flat]
        )
    loss = loss * masks_weight[mask]
    return -loss.sum() / student_masks.shape[0]


def student_teacher_global_softmax(student_outputs, teacher_output, student_temp):
    """
    This comment is outdated TODO fix. Leaving it for now so we remember the context

    This assumes that student_outputs : list[Tensor[2*batch_size, num_class_tokens, channel_size])
                 and  teacher_outputs : Tensor[2*batch_size, num_class_tokens, channel_size]
    The 2* is because there is two global views and they are concatenated in the batch dim
    in DINOv2 as far as I can tell.
    """
    total_loss = 0
    for s in student_outputs:
        lsm = F.log_softmax(s / student_temp, dim=-1)
        loss = torch.sum(teacher_output * lsm, dim=-1)
        total_loss -= loss.mean()
    return total_loss

##############################################
#CrL
##############################################
def haar_2d_OLD(field: torch.Tensor):
    """
    One-level 2D Haar wavelet decomposition.
    field: (H, W), H and W must be even.
    Returns LL, LH, HL, HH each of shape (H//2, W//2).

    What the four subbands mean physically:
    LL: average of average. The smooth, low-frequency content of the patch. A cell with a warm temperature surrounded by warm neighbours will have a large LL coefficient. This captures the large-scale spatial mean.
    LH: average of difference (horizontal edges). Large where there is a sharp contrast between left and right columns within the smoothed rows. Captures east-west gradients.
    HL: difference of average (vertical edges). Large where there is a sharp contrast between top and bottom rows. Captures north-south gradients.
    HH: difference of difference (diagonal edges). Large at point features and diagonal patterns. Captures checkerboard-like variation.
    """
    c = 2 ** -0.5   # 1/sqrt(2) — orthonormal Haar scaling
#    Take pairs of adjacent rows. L is the row-average (low frequency — smooth variation between rows). H is the row-difference (high frequency — how much two adjacent rows differ). Both have shape (H//2, W). This is a 1D Haar along the vertical direction.
    L = (field[0::2, :] + field[1::2, :]) * c
    H = (field[0::2, :] - field[1::2, :]) * c

#    Now take pairs of adjacent columns within L and H. This is the 1D Haar along the horizontal direction, applied to both halves. All four outputs have shape (H//2, W//2).
    LL = (L[:, 0::2] + L[:, 1::2]) * c
    LH = (L[:, 0::2] - L[:, 1::2]) * c
    HL = (H[:, 0::2] + H[:, 1::2]) * c
    HH = (H[:, 0::2] - H[:, 1::2]) * c

    return LL, LH, HL, HH

def haar_2d(field: torch.Tensor):
    """
    One-level 2D Haar wavelet decomposition over the LAST TWO dims.
    field: (..., H, W), H and W must be even.
    Returns LL, LH, HL, HH each of shape (..., H//2, W//2).
    """
    c = 2 ** -0.5  # 1/sqrt(2) — orthonormal Haar scaling

    # 1D Haar along rows (second-to-last dim)
    L = (field[..., 0::2, :] + field[..., 1::2, :]) * c
    H = (field[..., 0::2, :] - field[..., 1::2, :]) * c

    # 1D Haar along columns (last dim)
    LL = (L[..., 0::2] + L[..., 1::2]) * c
    LH = (L[..., 0::2] - L[..., 1::2]) * c
    HL = (H[..., 0::2] + H[..., 1::2]) * c
    HH = (H[..., 0::2] - H[..., 1::2]) * c

    return LL, LH, HL, HH


def global_fft_mse(
    target: torch.Tensor,
    pred: torch.Tensor,
    target_coords_raw: torch.Tensor,
    weights_channels: torch.Tensor | None,
    weights_points: torch.Tensor | None,
    template_path: str = "",
    freq_weight_power: float = 0.0,
    stream_name: str = "",
):
    """
    Global 2D FFT-based spectral MSE using template-based regridding.

    Follows the same regridding approach as global_haar_wavelet_reshape:
      1. Load template latitude/longitude (2D, shape ny x nx from y and x axes)
      2. For each output grid point find the nearest input point (NearestNDInterpolator)
      3. Gather: values_on_grid = values[Isort], reshape to (ny, nx)
      4. Apply 2D real FFT to both target and pred grids
      5. Compute MSE between the complex spectra (real and imaginary parts separately)
         optionally weighted by frequency magnitude raised to freq_weight_power

    The spectral MSE penalises errors at all spatial frequencies simultaneously.
    freq_weight_power controls the frequency weighting:
        0.0  — equal weight to all frequencies (default)
        1.0  — linearly upweight high frequencies (emphasise fine-scale structure)
       -1.0  — linearly downweight high frequencies (emphasise large-scale structure)
        2.0  — quadratic upweight (strongly emphasise fine-scale structure)

    The loss per channel is normalised by the spatial variance of the target field
    so channels with different magnitudes are comparable.

    Template output grid is cached. Isort is recomputed each call because
    input points change batch to batch due to masking.

    Args:
        target            : (num_points, num_channels)
        pred              : (ens_size, num_points, num_channels)
        target_coords_raw : (num_points, 2) — geographic (lat, lon) degrees
        weights_channels  : (num_channels,) or None
        weights_points    : unused, kept for API consistency
        template_path     : path to NetCDF template with 2D latitude/longitude
        freq_weight_power : exponent for frequency-based weighting of spectral MSE
        stream_name       : used for debug prints and plot filtering

    Returns:
        loss     : scalar
        loss_chs : (num_channels,) per-channel loss
    """
    import math as _math_fft
    import numpy as _np_fft

    num_points, num_channels = target.shape
    dev       = target.device
    pred_mean = pred.mean(0)

    # --- load and cache template output grid ---
    _grid_key  = f'_fft_template_grid_{template_path}'
    _shape_key = f'_fft_template_shape_{template_path}'

    template_grid = getattr(global_fft_mse, _grid_key,  None)
    ny_nx         = getattr(global_fft_mse, _shape_key, None)

    if template_grid is None:
        if not template_path:
            _key = f'_fft_no_template_reported_{stream_name}'
            if not getattr(global_fft_mse, _key, False):
                setattr(global_fft_mse, _key, True)
                print(
                    f"[global_fft_mse] stream={stream_name} "
                    f"template_path is empty. Setting loss to zero."
                )
            return (
                torch.tensor(0.0, device=dev, requires_grad=True),
                torch.zeros(num_channels, device=dev),
            )

        try:
            import xarray as _xr_fft

            template  = _xr_fft.open_dataset(template_path)
            olat      = template.latitude.values.flatten()   # (ny*nx,) C-order
            olon      = template.longitude.values.flatten()
            ny        = len(template.y.values)
            nx        = len(template.x.values)

            template_grid = _np_fft.stack([olat, olon], axis=1)  # (ny*nx, 2)
            setattr(global_fft_mse, _grid_key,  template_grid)
            setattr(global_fft_mse, _shape_key, (ny, nx))
            ny_nx = (ny, nx)

            print(
                f"[global_fft_mse] stream={stream_name} "
                f"template loaded: grid=({ny}x{nx})  "
                f"n_output_points={ny*nx}"
            )

        except Exception as _e:
            _key = f'_fft_template_error_reported_{stream_name}'
            if not getattr(global_fft_mse, _key, False):
                setattr(global_fft_mse, _key, True)
                print(
                    f"[global_fft_mse] stream={stream_name} "
                    f"failed to load template '{template_path}': {_e}. "
                    f"Setting loss to zero."
                )
            return (
                torch.tensor(0.0, device=dev, requires_grad=True),
                torch.zeros(num_channels, device=dev),
            )

    ny, nx = ny_nx

    # --- build Isort fresh each call ---
    import scipy.interpolate as _sci_fft

    ilat    = target_coords_raw[:, 0].cpu().numpy()
    ilon    = target_coords_raw[:, 1].cpu().numpy()
    ipoints = _np_fft.concatenate([ilat[:, None], ilon[:, None]], axis=1)

    interpolator = _sci_fft.NearestNDInterpolator(
        ipoints, _np_fft.arange(len(ilat))
    )
    Isort = interpolator(template_grid).astype(int)   # (ny*nx,)

    # --- gather values onto 2D grid ---
    Isort_t    = torch.from_numpy(Isort).long().to(dev)
    t_flat     = target.float()[Isort_t]      # (ny*nx, C)
    p_flat     = pred_mean.float()[Isort_t]

    t_grid_raw = t_flat.view(ny, nx, num_channels)   # (ny, nx, C)
    p_grid_raw = p_flat.view(ny, nx, num_channels)

    # --- build frequency weight matrix ---
    # freq_ky: (ny, 1),  freq_kx: (1, nx//2+1)
    # rfft2 output has shape (ny, nx//2+1)
    ky = torch.fft.fftfreq(ny, device=dev)                    # (ny,)
    kx = torch.fft.rfftfreq(nx, device=dev)                   # (nx//2+1,)
    freq_mag = torch.sqrt(
        ky[:, None] ** 2 + kx[None, :] ** 2
    )                                                          # (ny, nx//2+1)
    if freq_weight_power != 0.0:
        freq_weight = (freq_mag + 1e-8) ** freq_weight_power  # avoid zero
    else:
        freq_weight = torch.ones_like(freq_mag)

    # --- debug parameters ---
    DEBUG_FFT_PLOT  = True
    DEBUG_PLOT_EVERY_N = 4096
    DEBUG_OUT_DIR   = "/leonardo_scratch/large/userexternal/clussana/wg_debug_fft"
#    DEBUG_ZOOM_LAT_MIN = 57.0
#    DEBUG_ZOOM_LAT_MAX = 62.0
#    DEBUG_ZOOM_LON_MIN = 4.0
#    DEBUG_ZOOM_LON_MAX = 12.0
    # set all four to None for full field:
    DEBUG_ZOOM_LAT_MIN = DEBUG_ZOOM_LAT_MAX = DEBUG_ZOOM_LON_MIN = DEBUG_ZOOM_LON_MAX = None

    _counter_key = '_global_fft_call_count'
    _call_count  = getattr(global_fft_mse, _counter_key, 0)
    if stream_name == "NORA3":
        setattr(global_fft_mse, _counter_key, _call_count + 1)

    lat_min_v = float(template_grid[:, 0].min())
    lat_max_v = float(template_grid[:, 0].max())
    lon_min_v = float(template_grid[:, 1].min())
    lon_max_v = float(template_grid[:, 1].max())

    # --- plot gridded field ---
    if DEBUG_FFT_PLOT \
            and stream_name == "NORA3" \
            and _call_count % DEBUG_PLOT_EVERY_N == 0:

        import os
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as _plt_fft

        os.makedirs(DEBUG_OUT_DIR, exist_ok=True)

        _do_zoom = all(v is not None for v in [
            DEBUG_ZOOM_LAT_MIN, DEBUG_ZOOM_LAT_MAX,
            DEBUG_ZOOM_LON_MIN, DEBUG_ZOOM_LON_MAX,
        ])

        for c in range(num_channels):
            t_np    = t_grid_raw[:, :, c].detach().cpu().float().numpy()
            p_np    = p_grid_raw[:, :, c].detach().cpu().float().numpy()
            diff_np = t_np - p_np

            if _do_zoom:
                _lat_ax = _np_fft.linspace(lat_min_v, lat_max_v, ny)
                _lon_ax = _np_fft.linspace(lon_min_v, lon_max_v, nx)
                _r0 = max(0, int(_np_fft.searchsorted(_lat_ax, DEBUG_ZOOM_LAT_MIN)))
                _r1 = min(ny, int(_np_fft.searchsorted(_lat_ax, DEBUG_ZOOM_LAT_MAX)) + 1)
                _c0 = max(0, int(_np_fft.searchsorted(_lon_ax, DEBUG_ZOOM_LON_MIN)))
                _c1 = min(nx, int(_np_fft.searchsorted(_lon_ax, DEBUG_ZOOM_LON_MAX)) + 1)
                t_plot    = t_np[_r0:_r1, _c0:_c1]
                p_plot    = p_np[_r0:_r1, _c0:_c1]
                diff_plot = diff_np[_r0:_r1, _c0:_c1]
                _extent   = [DEBUG_ZOOM_LON_MIN, DEBUG_ZOOM_LON_MAX,
                             DEBUG_ZOOM_LAT_MIN, DEBUG_ZOOM_LAT_MAX]
                _zoom_str = (f'zoom=[{DEBUG_ZOOM_LAT_MIN},{DEBUG_ZOOM_LAT_MAX}]N '
                             f'[{DEBUG_ZOOM_LON_MIN},{DEBUG_ZOOM_LON_MAX}]E')
            else:
                t_plot    = t_np
                p_plot    = p_np
                diff_plot = diff_np
                _extent   = [lon_min_v, lon_max_v, lat_min_v, lat_max_v]
                _zoom_str = 'full field'

            if t_plot.size == 0:
                continue

            p2,  p98 = _np_fft.percentile(t_plot,    2), _np_fft.percentile(t_plot,   98)
            d2,  d98 = _np_fft.percentile(diff_plot, 2), _np_fft.percentile(diff_plot, 98)
            dabs     = max(abs(d2), abs(d98), 1e-6)

            _imshow_kw = dict(origin='lower', aspect='auto',
                              interpolation='nearest', extent=_extent)

            # --- row 0: spatial field ---
            fig, axes = _plt_fft.subplots(2, 3, figsize=(18, 10))

            im0 = axes[0, 0].imshow(t_plot, cmap='RdBu_r',
                                    vmin=p2, vmax=p98, **_imshow_kw)
            axes[0, 0].set_title(f'target grid  ch={c}  ({ny}x{nx})')
            axes[0, 0].set_xlabel('longitude')
            axes[0, 0].set_ylabel('latitude')
            _plt_fft.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)

            im1 = axes[0, 1].imshow(p_plot, cmap='RdBu_r',
                                    vmin=p2, vmax=p98, **_imshow_kw)
            axes[0, 1].set_title(f'pred grid  ch={c}')
            axes[0, 1].set_xlabel('longitude')
            _plt_fft.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

            im2 = axes[0, 2].imshow(diff_plot, cmap='bwr',
                                    vmin=-dabs, vmax=dabs, **_imshow_kw)
            axes[0, 2].set_title(f'target-pred  ch={c}')
            axes[0, 2].set_xlabel('longitude')
            _plt_fft.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.04)

            for ax in axes[0]:
                ax.grid(True, lw=0.3, alpha=0.3)

            # --- row 1: power spectra ---
            t_fft_np = _np_fft.abs(
                _np_fft.fft.rfft2(t_np)
            ) ** 2   # (ny, nx//2+1) power spectrum
            p_fft_np = _np_fft.abs(
                _np_fft.fft.rfft2(p_np)
            ) ** 2

            # 1D power spectrum (average over angles) for comparison
            freq_mag_np = _np_fft.sqrt(
                _np_fft.fft.fftfreq(ny)[:, None] ** 2 +
                _np_fft.fft.rfftfreq(nx)[None, :] ** 2
            ).flatten()
            t_pwr_flat = t_fft_np.flatten()
            p_pwr_flat = p_fft_np.flatten()

            # bin by frequency magnitude
            n_bins     = 50
            freq_edges = _np_fft.linspace(0, freq_mag_np.max(), n_bins + 1)
            t_pwr_bins = _np_fft.zeros(n_bins)
            p_pwr_bins = _np_fft.zeros(n_bins)
            for b in range(n_bins):
                mask = (freq_mag_np >= freq_edges[b]) & (freq_mag_np < freq_edges[b + 1])
                if mask.sum() > 0:
                    t_pwr_bins[b] = t_pwr_flat[mask].mean()
                    p_pwr_bins[b] = p_pwr_flat[mask].mean()
            freq_centres = 0.5 * (freq_edges[:-1] + freq_edges[1:])

            axes[1, 0].semilogy(freq_centres, t_pwr_bins + 1e-10,
                                label='target', color='blue')
            axes[1, 0].semilogy(freq_centres, p_pwr_bins + 1e-10,
                                label='pred',   color='red',  linestyle='--')
            axes[1, 0].set_title(f'1D power spectrum  ch={c}')
            axes[1, 0].set_xlabel('spatial frequency')
            axes[1, 0].set_ylabel('power (log)')
            axes[1, 0].legend()
            axes[1, 0].grid(True, lw=0.3, alpha=0.3)

            # 2D power spectrum target
            im3 = axes[1, 1].imshow(
                _np_fft.log10(t_fft_np + 1e-10),
                origin='lower', aspect='auto', interpolation='nearest',
                cmap='viridis'
            )
            axes[1, 1].set_title(f'log10 power target  ch={c}')
            axes[1, 1].set_xlabel('kx')
            axes[1, 1].set_ylabel('ky')
            _plt_fft.colorbar(im3, ax=axes[1, 1], fraction=0.046, pad=0.04)

            # 2D power spectrum pred
            im4 = axes[1, 2].imshow(
                _np_fft.log10(p_fft_np + 1e-10),
                origin='lower', aspect='auto', interpolation='nearest',
                cmap='viridis'
            )
            axes[1, 2].set_title(f'log10 power pred  ch={c}')
            axes[1, 2].set_xlabel('kx')
            _plt_fft.colorbar(im4, ax=axes[1, 2], fraction=0.046, pad=0.04)

            _plt_fft.suptitle(
                f'global_fft_mse  stream={stream_name}  ch={c}  '
                f'call={_call_count}  grid=({ny}x{nx})  '
                f'{_zoom_str}  '
                f'freq_weight_power={freq_weight_power}',
                fontsize=10
            )
            _plt_fft.tight_layout()
            out_path = os.path.join(
                DEBUG_OUT_DIR,
                f'fft_{stream_name}_ch{c}_call{_call_count:06d}.png'
            )
            _plt_fft.savefig(out_path, dpi=120, bbox_inches='tight')
            _plt_fft.close(fig)
            print(f"[global_fft_mse plot] {stream_name} ch={c} "
                  f"call={_call_count} saved to {out_path}")

    # --- compute FFT loss per channel ---
    loss_chs = torch.zeros(num_channels, device=dev)

    for c in range(num_channels):
        t_field = t_grid_raw[:, :, c]   # (ny, nx)
        p_field = p_grid_raw[:, :, c]

        # 2D real FFT — output shape (ny, nx//2+1) complex
        t_fft = torch.fft.rfft2(t_field)   # (ny, nx//2+1)
        p_fft = torch.fft.rfft2(p_field)

        # MSE on real and imaginary parts separately
        diff_real = (t_fft.real - p_fft.real) ** 2
        diff_imag = (t_fft.imag - p_fft.imag) ** 2
        diff_sq   = diff_real + diff_imag   # (ny, nx//2+1)

        # apply frequency weight
        weighted = diff_sq * freq_weight    # (ny, nx//2+1)

        # mean over all frequency bins
        spectral_mse = weighted.mean()

        # normalise by spatial variance of target channel
        field_var    = t_field.var().clamp(min=1e-8)
        loss_chs[c]  = spectral_mse / field_var

    if weights_channels is not None:
        loss = torch.mean(loss_chs * weights_channels.to(dev))
    else:
        loss = torch.mean(loss_chs)

    return loss, loss_chs


# ---------------------------------------------------------------------------
# Regridding geometry cache for the *_reshape_* Haar losses.
#
# The geometry of regridding scattered points onto the template (nearest-
# neighbour indices, in-domain mask, optional linear weights) depends only on
# the template and the target coordinates, not on the values. Building it
# costs several KD-trees over ~1e6 points per call, and every Haar loss used to
# rebuild it. It is now cached and shared by all losses that call
# _reshape_regrid_to_grid.
#
# Multi-GPU / multi-node: the cache is per process (each rank has its own),
# holds only deterministic functions of (template, coordinates), and is never
# communicated, so ranks cannot diverge or block each other. Not checkpointed;
# rebuilt after a restart.
# Correctness: a hit requires the coordinates to be exactly equal to the
# cached ones (hash for lookup, then np.array_equal), so a hash collision or
# changed coordinates can never return wrong indices; changing coordinates
# simply miss and cost the same as without the cache.
# Results are bit-identical to the uncached path.
# ---------------------------------------------------------------------------
REGRID_CACHE_ENABLE = True
REGRID_CACHE_MAX_ENTRIES = 4      # LRU entries (per process, all streams)
# print regrid-cache hit statistics every N lookups (0 = never; default off).
# Set WEATHERGEN_REGRID_CACHE_REPORT_EVERY=500 to see them.
REGRID_CACHE_REPORT_EVERY = int(os.environ.get("WEATHERGEN_REGRID_CACHE_REPORT_EVERY", "0"))

_REGRID_CACHE: "OrderedDict[tuple, dict]" = None  # created lazily
_REGRID_STATS = {"lookups": 0, "hits": 0, "miss_time": 0.0, "misses": 0}
_TEMPLATE_INFO: list = []  # [(template_array, fingerprint, tmpl_dx)]


def _fingerprint(arr) -> str:
    import hashlib

    a = np.ascontiguousarray(arr)
    h = hashlib.blake2b(digest_size=16)
    h.update(str((a.dtype.str, a.shape)).encode())
    h.update(a.data)
    return h.hexdigest()


def _template_info(template_grid):
    """(fingerprint, median nearest-neighbour spacing) of a template, computed once."""
    for arr, fp, dx in _TEMPLATE_INFO:
        if arr is template_grid:
            return fp, dx
    from scipy.spatial import cKDTree as _cKDTree

    fp = _fingerprint(template_grid)
    for _arr, _fp, _dx in _TEMPLATE_INFO:   # same content held by another loss
        if _fp == fp:
            _TEMPLATE_INFO.append((template_grid, fp, _dx))
            return fp, _dx
    _tmpl_nn, _ = _cKDTree(template_grid).query(template_grid, k=2)
    dx = float(np.median(_tmpl_nn[:, 1]))
    _TEMPLATE_INFO.append((template_grid, fp, dx))
    return fp, dx


def _regrid_geometry_nearest(ipoints, template_grid, tmpl_dx):
    """Nearest-neighbour indices and in-domain mask (numpy). Same maths as before."""
    import scipy.interpolate as _sci
    from scipy.spatial import cKDTree as _cKDTree

    interpolator = _sci.NearestNDInterpolator(ipoints, np.arange(ipoints.shape[0]))
    Isort = interpolator(template_grid).astype(int)

    # --- domain crop: mask template cells with no nearby data point ---
    # template_grid is the FULL (uncropped) grid. Under a regional `domain:` the
    # data covers only a sub-box, and NearestNDInterpolator extrapolates every
    # outside cell to the nearest edge point, smearing it across the sphere.
    # Reject cells whose nearest actual data point is far away. The radius is
    # scaled by the coarser of {template spacing, data spacing} so a legitimately
    # coarse stream (ERA5) on a fine template (MEPS) fills its natural footprint
    # while genuine out-of-domain cells are still rejected.
    if ipoints.shape[0] >= 2:
        _tree_data = _cKDTree(ipoints)
        _self_nn, _ = _tree_data.query(ipoints, k=2)
        _data_dx = float(np.median(_self_nn[:, 1]))
    else:
        _tree_data = _cKDTree(ipoints)
        _data_dx = tmpl_dx
    _max_dist = max(max(tmpl_dx, _data_dx) * 2.0, 1e-6)
    _data_nn, _ = _tree_data.query(template_grid, k=1)
    valid = _data_nn <= _max_dist
    return Isort, valid


def _regrid_geometry_linear(ipoints, template_grid):
    """Barycentric weights (numpy) or an error string. Same maths as before."""
    if ipoints.shape[0] < 3:
        return None
    try:
        from scipy.spatial import Delaunay as _Delaunay

        _tri = _Delaunay(ipoints)
        _simplex = _tri.find_simplex(template_grid)
        _inside = _simplex >= 0
        if not _inside.any():
            return None
        _sx = _simplex[_inside]
        _T = _tri.transform[_sx, :2]
        _r = template_grid[_inside] - _tri.transform[_sx, 2]
        _bary2 = np.einsum("mij,mj->mi", _T, _r)
        _bary = np.concatenate([_bary2, 1.0 - _bary2.sum(axis=1, keepdims=True)], axis=1)
        _verts = _tri.simplices[_sx]
        _rows = np.repeat(np.flatnonzero(_inside), 3)
        _cols = _verts.reshape(-1)
        _wts = _bary.reshape(-1).astype(np.float32)
        return {"inside": _inside, "rows": _rows, "cols": _cols, "wts": _wts}
    except Exception as _e_lin:
        return str(_e_lin)


def _regrid_geometry(ipoints, template_grid, regrid_method, dev):
    """
    Geometry for _reshape_regrid_to_grid as device tensors:
      {"Isort": (M,) long, "valid": (M,) bool,
       "lin": None | error str | {"W": sparse (M,N), "inside": (M,1) bool}}
    Cached per process (see REGRID_CACHE_* above).
    """
    import time
    from collections import OrderedDict

    global _REGRID_CACHE
    want_linear = regrid_method == "linear"
    fp_tmpl, tmpl_dx = _template_info(template_grid)

    entry = None
    key = None
    if REGRID_CACHE_ENABLE:
        if _REGRID_CACHE is None:
            _REGRID_CACHE = OrderedDict()
        key = (fp_tmpl, _fingerprint(ipoints))
        _REGRID_STATS["lookups"] += 1
        entry = _REGRID_CACHE.get(key)
        if entry is not None and not np.array_equal(entry["ipoints"], ipoints):
            entry = None  # hash collision: never trust it
        if entry is not None:
            _REGRID_STATS["hits"] += 1
            _REGRID_CACHE.move_to_end(key)

    t0 = time.perf_counter()
    computed = False
    if entry is None:
        Isort, valid = _regrid_geometry_nearest(ipoints, template_grid, tmpl_dx)
        entry = {"ipoints": ipoints.copy(), "Isort": Isort, "valid": valid,
                 "lin_np": "not_computed", "dev": {}}
        computed = True
    if want_linear and isinstance(entry["lin_np"], str) and entry["lin_np"] == "not_computed":
        entry["lin_np"] = _regrid_geometry_linear(ipoints, template_grid)
        entry["dev"] = {}  # device copies lack the linear weights
        computed = True
    if computed:
        _REGRID_STATS["misses"] += 1
        _REGRID_STATS["miss_time"] += time.perf_counter() - t0
        if REGRID_CACHE_ENABLE:
            _REGRID_CACHE[key] = entry
            _REGRID_CACHE.move_to_end(key)
            while len(_REGRID_CACHE) > max(REGRID_CACHE_MAX_ENTRIES, 1):
                _REGRID_CACHE.popitem(last=False)

    # device tensors (one copy per device per entry)
    dkey = str(dev)
    d = entry["dev"].get(dkey)
    if d is None or (want_linear and "lin" not in d):
        d = {
            "Isort": torch.from_numpy(entry["Isort"]).long().to(dev),
            "valid": torch.from_numpy(entry["valid"]).to(dev),
        }
        lin_np = entry["lin_np"]
        if want_linear:
            if isinstance(lin_np, dict):
                W = torch.sparse_coo_tensor(
                    torch.from_numpy(np.stack([lin_np["rows"], lin_np["cols"]])).long(),
                    torch.from_numpy(lin_np["wts"]),
                    size=(template_grid.shape[0], ipoints.shape[0]),
                    device=dev,
                    check_invariants=False,
                ).coalesce()
                d["lin"] = {"W": W,
                            "inside": torch.from_numpy(lin_np["inside"]).to(dev).unsqueeze(-1)}
            else:
                d["lin"] = lin_np  # None or error string
        entry["dev"][dkey] = d

    n = REGRID_CACHE_REPORT_EVERY
    if REGRID_CACHE_ENABLE and n > 0 and _REGRID_STATS["lookups"] % n == 0:
        s = _REGRID_STATS
        avg_miss = s["miss_time"] / max(s["misses"], 1)
        print(
            f"[regrid_cache] lookups={s['lookups']} hits={s['hits']} "
            f"({100.0 * s['hits'] / max(s['lookups'], 1):.1f}%) "
            f"entries={len(_REGRID_CACHE)} avg_build_time={avg_miss:.2f}s"
        )
    return d


def _reshape_regrid_to_grid(
    target,
    pred_mean,
    target_coords_raw,
    template_grid,
    ny,
    nx,
    num_channels,
    dev,
    regrid_method="nearest",
    stream_name="",
    _report_owner=None,
):
    """
    Regrid a scattered (points, channels) target/pred pair onto the fixed 2D
    template grid, returning flat (ny*nx, C) tensors plus a per-cell validity mask.

    Shared by the *_reshape_varweighted family so the domain-crop fix and the
    nearest/linear regridding option stay identical across them. The geometry
    (indices, mask, linear weights) is cached per process; see REGRID_CACHE_*.

    Returns
    -------
    t_flat, p_flat : (ny*nx, C) float tensors gathered onto the template grid.
    valid_cell     : (ny*nx,) bool; False for template cells with no nearby data
                     point (out-of-domain under a regional crop). On those cells
                     p_flat is set equal to t_flat.detach() so every Haar
                     coefficient of (target - pred) vanishes and the cell is
                     loss-neutral.
    empty          : bool; True if NO cell is valid (template/domain mismatch),
                     in which case the caller should return a zero loss.

    regrid_method:
      "nearest" : block replication via NearestNDInterpolator index gather —
                  exact original behaviour.
      "linear"  : barycentric (bilinear-on-a-triangulation) resampling, applied
                  as a differentiable sparse weight matrix to both target and
                  pred. Cells outside the source convex hull fall back to nearest.
    """
    owner = _report_owner  # object to hang one-shot warning flags on (a function)

    ilat = target_coords_raw[:, 0].cpu().numpy()
    ilon = target_coords_raw[:, 1].cpu().numpy()
    ipoints = np.concatenate([ilat[:, None], ilon[:, None]], axis=1)

    geo = _regrid_geometry(ipoints, template_grid, regrid_method, dev)
    Isort_t = geo["Isort"]
    valid_cell = geo["valid"]

    # nearest gather
    t_flat = target.float()[Isort_t]
    p_flat = pred_mean.float()[Isort_t]

    _valid_c = valid_cell.unsqueeze(-1)
    p_flat = torch.where(_valid_c, p_flat, t_flat.detach())

    # --- optional linear (barycentric) regridding ---
    if regrid_method == "linear":
        lin = geo.get("lin")
        if isinstance(lin, dict):
            _t_lin = torch.sparse.mm(lin["W"], target.float())
            _p_lin = torch.sparse.mm(lin["W"], pred_mean.float())
            t_flat = torch.where(lin["inside"], _t_lin, t_flat)
            p_flat = torch.where(lin["inside"], _p_lin, p_flat)
            p_flat = torch.where(_valid_c, p_flat, t_flat.detach())
        elif isinstance(lin, str) and owner is not None:
            _key = f"_regrid_linear_failed_{stream_name}"
            if not getattr(owner, _key, False):
                setattr(owner, _key, True)
                print(
                    f"[reshape_regrid] stream={stream_name} linear regrid "
                    f"failed ({lin}); falling back to nearest."
                )
    elif regrid_method != "nearest":
        if owner is not None:
            _key = f"_regrid_bad_method_{stream_name}"
            if not getattr(owner, _key, False):
                setattr(owner, _key, True)
                print(
                    f"[reshape_regrid] stream={stream_name} unknown "
                    f"regrid_method={regrid_method!r}; using nearest."
                )

    empty = not bool(valid_cell.any())
    return t_flat, p_flat, valid_cell, empty


def _haar_grid_offset(factor: int, enabled: bool, owner=None, stream_name: str = ""):
    """
    Random offset (dy, dx), each in [0, factor), of the Haar block lattice ("cycle
    spinning"). The Haar losses cut the template grid into fixed squares of 2..2**L
    points; with a fixed lattice, a model rewarded for variability (CRPS, energy) can
    learn steps exactly on the block edges (seen as 16/32/64-point blocks in e05/e05b
    members). A new random offset every training step moves the edges, so such steps no
    longer pay. Only while gradients are on (training): validation keeps offset (0, 0)
    and stays comparable. Target and members always get the same offset.
    """
    if not enabled or factor <= 1 or not torch.is_grad_enabled():
        return 0, 0
    if owner is not None:
        _key = f"_haar_shift_reported_{stream_name}"
        if not getattr(owner, _key, False):
            setattr(owner, _key, True)
            print(f"[{owner.__name__}] stream={stream_name}: random Haar grid offset "
                  f"0..{factor - 1} per training step (haar_random_shift)")
    return random.randrange(factor), random.randrange(factor)


def _haar_rotation_angle(prob: float, owner=None, stream_name: str = ""):
    """
    Random rotation angle (radians) of the gridded fields before the Haar transform, or
    None. With probability `prob` per training step an angle is drawn uniformly in
    [0, pi/2) (multiples of 90 degrees only swap or flip the Haar bands, which the CRPS
    and the MSE do not see). The Haar blocks then have a random orientation relative to
    the fields, so a pattern along any direction (e.g. streaks along one grid diagonal,
    invisible to the axis-aligned bands) shows in the coefficients. Only while gradients
    are on (training): validation is never rotated and stays comparable. Target and
    members always get the same rotation (haar_random_rotation).
    """
    if prob <= 0.0 or not torch.is_grad_enabled():
        return None
    if owner is not None:
        _key = f"_haar_rotation_reported_{stream_name}"
        if not getattr(owner, _key, False):
            setattr(owner, _key, True)
            print(f"[{owner.__name__}] stream={stream_name}: random rotation of the fields "
                  f"before the Haar transform with probability {prob:g} per training step "
                  f"(angle uniform in 0..90 degrees; haar_random_rotation)")
    if random.random() >= prob:
        return None
    return random.uniform(0.0, 0.5 * math.pi)


def _rotate_grids(fields: list, vmask: torch.Tensor, theta: float):
    """
    Rotate gridded fields by the angle theta (radians) about the grid centre, bilinear,
    onto a canvas large enough to hold the whole rotated grid (no cell is lost). The grid
    spacing is assumed equal along x and y (true for the CARRA2 / MEPS grids).

    fields: list of tensors (..., H, W) (gradients flow through the interpolation)
    vmask : (..., H, W) validity (1 = valid, 0 = invalid), float or bool
    Returns (rotated fields, rotated validity as bool). A rotated cell is valid only if
    all source cells of its bilinear stencil are valid (conservative: no value is built
    from invalid cells); everything outside the source grid is invalid.
    """
    H, W = fields[0].shape[-2], fields[0].shape[-1]
    dev = fields[0].device
    c, s = math.cos(theta), math.sin(theta)
    Ho = int(math.ceil(abs(H * c) + abs(W * s)))
    Wo = int(math.ceil(abs(W * c) + abs(H * s)))
    yo = torch.arange(Ho, device=dev, dtype=torch.float32) - (Ho - 1) / 2.0
    xo = torch.arange(Wo, device=dev, dtype=torch.float32) - (Wo - 1) / 2.0
    Yo, Xo = torch.meshgrid(yo, xo, indexing="ij")
    # output cell -> source position (inverse rotation), in source index units
    xs = c * Xo + s * Yo + (W - 1) / 2.0
    ys = -s * Xo + c * Yo + (H - 1) / 2.0
    # normalised coordinates for grid_sample (align_corners=True: -1 / +1 = first / last cell)
    grid = torch.stack([2.0 * xs / max(W - 1, 1) - 1.0, 2.0 * ys / max(H - 1, 1) - 1.0], dim=-1)
    grid = grid.unsqueeze(0)                                                  # (1,Ho,Wo,2)

    def _rot(f):
        lead = f.shape[:-2]
        x = f.reshape(1, -1, H, W).float()
        y = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        return y.reshape(*lead, Ho, Wo)

    out = [_rot(f) for f in fields]
    v_rot = _rot(vmask.float()) >= 1.0 - 1e-4
    return out, v_rot


def global_haar_wavelet_reshape_varweighted(
    target: torch.Tensor,
    pred: torch.Tensor,
    target_coords_raw: torch.Tensor,
    weights_channels: torch.Tensor | None,
    weights_points: torch.Tensor | None,
    template_path: str = "",
    detail_weight: float = 2.0,
    num_levels: int = 3,
    var_weight_epsilon: float = 1e-3,
    stream_name: str = "",
    regrid_method: str = "nearest",
    level_start: int = 0,
    haar_random_shift: bool = False,
    level_norm: bool = False,
    haar_random_rotation: float = 0.0,
):
    """
    Global 2D Haar wavelet MSE with inverse-variance spatial weighting.
    haar_random_shift: random offset of the Haar block lattice in training
    (see _haar_grid_offset).
    haar_random_rotation: probability per training step of rotating target and prediction
    by a random angle in [0, 90) degrees before the Haar transform (as in the Haar CRPS;
    see _haar_rotation_angle). There is no diag_bands option here: the squared error is
    unchanged by rotating the (LH, HL) pair, so diagonal bands would add nothing.
    level_norm: divide every level by s_l**2, the mean square of the target detail
    coefficients at that level (per sample and channel, over valid positions), and use
    var_weight_epsilon * s_l**2 in the weights. Puts all levels on the same footing
    (without it the coarsest levels dominate). The level losses are then dimensionless,
    so they are not divided by the field variance; only fully valid positions enter the
    weighted means (see _haar_level_valid).
    Missing (NaN) target values are handled as in the Haar CRPS: set to 0 in the target
    and the prediction (error 0 there) and left out of the statistics.

    Identical to global_haar_wavelet_reshape except that at each Haar level
    the detail subband MSE is weighted by the inverse of the local target
    variance at that spatial scale. Regions where the target is smooth
    (low local variance, e.g. sea for 2m temperature) receive higher weight,
    penalising prediction errors there more strongly. Regions where the
    target is rough (high local variance, e.g. complex terrain) receive
    lower weight.

    The local variance at level lvl and position (i,j) is estimated directly
    from the Haar detail coefficients of the target at that level:
        local_var[i,j] = t_LH[i,j]**2 + t_HL[i,j]**2 + t_HH[i,j]**2
    This is exact for orthonormal Haar and requires no extra computation.
    The weight is then:
        weight[i,j] = 1.0 / (local_var[i,j] + var_weight_epsilon)
    Weights are normalised by their sum so the total contribution of each
    level is scale-invariant.

    Args:
        target              : (num_points, num_channels)
        pred                : (ens_size, num_points, num_channels)
        target_coords_raw   : (num_points, 2) — geographic (lat, lon) degrees
        weights_channels    : (num_channels,) or None
        weights_points      : unused
        template_path       : path to NetCDF template with 2D lat/lon
        detail_weight       : relative weight of LH/HL/HH vs each other
        num_levels          : number of Haar decomposition levels
        var_weight_epsilon  : floor for local variance to avoid division by
                              zero and to control the maximum upweighting of
                              smooth regions. Larger = less aggressive
                              weighting. Default 1e-3 (normalised units).
        stream_name         : used for debug prints and plot filtering

    Returns:
        loss     : scalar
        loss_chs : (num_channels,) per-channel loss
    """
    import math as _math_vw
    import numpy as _np_vw

    num_points, num_channels = target.shape
    dev       = target.device
    pred_mean = pred.mean(0)

    # missing (NaN) target values, as in the Haar CRPS: set to 0 in the target and in the
    # prediction (so the prediction equals the target there and the error is 0), and
    # marked invalid for the statistics (field variance, s_l). Without NaN nothing changes.
    nan_t = torch.isnan(target)
    has_nan = bool(nan_t.any())
    if has_nan:
        target = torch.where(nan_t, torch.zeros_like(target), target)
        pred_mean = torch.where(nan_t, torch.zeros_like(pred_mean), pred_mean)

    # --- load and cache template output grid ---
    _grid_key  = f'_vw_template_grid_{template_path}'
    _shape_key = f'_vw_template_shape_{template_path}'

    template_grid = getattr(global_haar_wavelet_reshape_varweighted, _grid_key,  None)
    ny_nx         = getattr(global_haar_wavelet_reshape_varweighted, _shape_key, None)

    if template_grid is None:
        if not template_path:
            _key = f'_vw_no_template_reported_{stream_name}'
            if not getattr(global_haar_wavelet_reshape_varweighted, _key, False):
                setattr(global_haar_wavelet_reshape_varweighted, _key, True)
                print(
                    f"[global_haar_varweighted] stream={stream_name} "
                    f"template_path is empty. Setting loss to zero."
                )
            return (
                torch.tensor(0.0, device=dev, requires_grad=True),
                torch.zeros(num_channels, device=dev),
            )

        try:
            if template_path.endswith(".npz"):
                import numpy as _np_npz
                _z = _np_npz.load(template_path)
                olat = _z["lat"]
                olon = _z["lon"]
                ny = int(_z["ny"])
                nx = int(_z["nx"])
            else:
                import xarray as _xr_vw
                template = _xr_vw.open_dataset(template_path)
                olat = template.latitude.values.flatten()
                olon = template.longitude.values.flatten()
                ny = len(template.y.values)
                nx = len(template.x.values)
                template.close()

            template_grid = _np_vw.stack([olat, olon], axis=1)
            setattr(global_haar_wavelet_reshape_varweighted, _grid_key,  template_grid)
            setattr(global_haar_wavelet_reshape_varweighted, _shape_key, (ny, nx))
            ny_nx = (ny, nx)

            print(
                f"[global_haar_varweighted] stream={stream_name} "
                f"template loaded: grid=({ny}x{nx})  "
                f"n_output_points={ny*nx}"
            )

        except Exception as _e:
            _key = f'_vw_template_error_reported_{stream_name}'
            if not getattr(global_haar_wavelet_reshape_varweighted, _key, False):
                setattr(global_haar_wavelet_reshape_varweighted, _key, True)
                print(
                    f"[global_haar_varweighted] stream={stream_name} "
                    f"failed to load template '{template_path}': {_e}. "
                    f"Setting loss to zero."
                )
            return (
                torch.tensor(0.0, device=dev, requires_grad=True),
                torch.zeros(num_channels, device=dev),
            )

    ny, nx = ny_nx

    # --- regrid scattered points onto template grid (shared helper) ---
    if has_nan:
        # the NaN indicator is regridded with the data (extra columns)
        _nan_cols = nan_t.to(target.dtype)
        t_flat, p_flat, valid_cell, _empty = _reshape_regrid_to_grid(
            torch.cat([target, _nan_cols], dim=1), torch.cat([pred_mean, _nan_cols], dim=1),
            target_coords_raw, template_grid, ny, nx,
            2 * num_channels, dev, regrid_method=regrid_method, stream_name=stream_name,
            _report_owner=global_haar_wavelet_reshape_varweighted,
        )
        nan_grid_raw = t_flat[:, num_channels:].reshape(ny, nx, num_channels) > 0
        t_flat = t_flat[:, :num_channels]
        p_flat = p_flat[:, :num_channels]
        # an invalid cell holds the value of its nearest point: make the prediction equal
        # to the target there as well (both 0 on NaN points already)
        p_flat = torch.where(nan_grid_raw.reshape(ny * nx, num_channels), t_flat.detach(), p_flat)
    else:
        t_flat, p_flat, valid_cell, _empty = _reshape_regrid_to_grid(
            target, pred_mean, target_coords_raw, template_grid, ny, nx,
            num_channels, dev, regrid_method=regrid_method, stream_name=stream_name,
            _report_owner=global_haar_wavelet_reshape_varweighted,
        )
        nan_grid_raw = None
    if _empty:
        _key = f'_vw_empty_domain_reported_{stream_name}'
        if not getattr(global_haar_wavelet_reshape_varweighted, _key, False):
            setattr(global_haar_wavelet_reshape_varweighted, _key, True)
            print(
                f"[global_haar_varweighted] stream={stream_name} no template cell "
                f"near any data point; check template_path vs domain. Loss=0."
            )
        return (
            torch.tensor(0.0, device=dev, requires_grad=True),
            torch.zeros(num_channels, device=dev),
        )

    t_grid_raw = t_flat.view(ny, nx, num_channels)
    p_grid_raw = p_flat.view(ny, nx, num_channels)

    # --- random rotation (training, optional): same rotation for target and prediction ---
    _theta = _haar_rotation_angle(float(haar_random_rotation),
                                  global_haar_wavelet_reshape_varweighted, stream_name)
    if _theta is not None:
        _vc0 = valid_cell.view(1, ny, nx).expand(num_channels, ny, nx)
        if nan_grid_raw is not None:
            _vc0 = _vc0 & ~nan_grid_raw.permute(2, 0, 1)
        (_tr, _pr), _vr = _rotate_grids(
            [t_grid_raw.permute(2, 0, 1), p_grid_raw.permute(2, 0, 1)], _vc0, _theta)
        _pr = torch.where(_vr, _pr, _tr.detach())      # invalid: prediction = target
        ny, nx = _tr.shape[-2], _tr.shape[-1]
        t_grid_raw = _tr.permute(1, 2, 0)
        p_grid_raw = _pr.permute(1, 2, 0)
        # per-channel validity after rotation: every cell "in the grid", the invalid ones
        # carried by the per-channel indicator (used by _valid_c below)
        valid_cell = torch.ones(ny * nx, dtype=torch.bool, device=dev)
        nan_grid_raw = ~_vr.permute(1, 2, 0)

    # --- pad to next multiple of 2^num_levels ---
    factor = 2 ** num_levels
    sy, sx = _haar_grid_offset(factor, haar_random_shift,
                               global_haar_wavelet_reshape_varweighted, stream_name)
    ny_p   = int(_math_vw.ceil((ny + sy) / factor)) * factor
    nx_p   = int(_math_vw.ceil((nx + sx) / factor)) * factor

    valid_grid_raw = valid_cell.view(ny, nx)  # (ny, nx) bool
    if ny_p > ny or nx_p > nx:
        t_grid = torch.zeros(ny_p, nx_p, num_channels, device=dev)
        p_grid = torch.zeros(ny_p, nx_p, num_channels, device=dev)
        t_grid[sy:sy + ny, sx:sx + nx, :] = t_grid_raw
        p_grid[sy:sy + ny, sx:sx + nx, :] = p_grid_raw
        # padded region is invalid too (target==pred==0 there, so it is already
        # loss-neutral, but exclude it from the field_var normaliser)
        valid_grid = torch.zeros(ny_p, nx_p, dtype=torch.bool, device=dev)
        valid_grid[sy:sy + ny, sx:sx + nx] = valid_grid_raw
        if nan_grid_raw is not None:
            nan_grid = torch.zeros(ny_p, nx_p, num_channels, dtype=torch.bool, device=dev)
            nan_grid[sy:sy + ny, sx:sx + nx, :] = nan_grid_raw
    else:
        t_grid = t_grid_raw
        p_grid = p_grid_raw
        valid_grid = valid_grid_raw
        if nan_grid_raw is not None:
            nan_grid = nan_grid_raw

    def _valid_c(c):
        # valid cells of channel c: near a data point and target not missing
        return valid_grid if nan_grid_raw is None else (valid_grid & ~nan_grid[:, :, c])

    # --- debug parameters ---
    DEBUG_VW_PLOT      = HAAR_DEBUG_ENABLE
    DEBUG_PLOT_EVERY_N = HAAR_DEBUG_EVERY_N
    DEBUG_OUT_DIR      = HAAR_DEBUG_OUT_DIR
#    DEBUG_ZOOM_LAT_MIN = 57.0
#    DEBUG_ZOOM_LAT_MAX = 62.0
#    DEBUG_ZOOM_LON_MIN = 4.0
#    DEBUG_ZOOM_LON_MAX = 12.0
    # set all four to None for full field:
    DEBUG_ZOOM_LAT_MIN = DEBUG_ZOOM_LAT_MAX = DEBUG_ZOOM_LON_MIN = DEBUG_ZOOM_LON_MAX = None

    _counter_key = f'_global_haar_vw_call_count_{stream_name}'
    _call_count  = getattr(global_haar_wavelet_reshape_varweighted, _counter_key, 0)
    if _haar_debug_on(stream_name):
        setattr(global_haar_wavelet_reshape_varweighted, _counter_key, _call_count + 1)

    lat_min_v = float(template_grid[:, 0].min())
    lat_max_v = float(template_grid[:, 0].max())
    lon_min_v = float(template_grid[:, 1].min())
    lon_max_v = float(template_grid[:, 1].max())

    def _apply_zoom_vw(arr_2d):
        if not all(v is not None for v in [
            DEBUG_ZOOM_LAT_MIN, DEBUG_ZOOM_LAT_MAX,
            DEBUG_ZOOM_LON_MIN, DEBUG_ZOOM_LON_MAX,
        ]):
            return arr_2d, [lon_min_v, lon_max_v, lat_min_v, lat_max_v], 'full field'
        _lat_ax = _np_vw.linspace(lat_min_v, lat_max_v, arr_2d.shape[0])
        _lon_ax = _np_vw.linspace(lon_min_v, lon_max_v, arr_2d.shape[1])
        _r0 = max(0, int(_np_vw.searchsorted(_lat_ax, DEBUG_ZOOM_LAT_MIN)))
        _r1 = min(arr_2d.shape[0],
                  int(_np_vw.searchsorted(_lat_ax, DEBUG_ZOOM_LAT_MAX)) + 1)
        _c0 = max(0, int(_np_vw.searchsorted(_lon_ax, DEBUG_ZOOM_LON_MIN)))
        _c1 = min(arr_2d.shape[1],
                  int(_np_vw.searchsorted(_lon_ax, DEBUG_ZOOM_LON_MAX)) + 1)
        _zstr = (f'zoom=[{DEBUG_ZOOM_LAT_MIN},{DEBUG_ZOOM_LAT_MAX}]N '
                 f'[{DEBUG_ZOOM_LON_MIN},{DEBUG_ZOOM_LON_MAX}]E')
        return arr_2d[_r0:_r1, _c0:_c1], \
               [DEBUG_ZOOM_LON_MIN, DEBUG_ZOOM_LON_MAX,
                DEBUG_ZOOM_LAT_MIN, DEBUG_ZOOM_LAT_MAX], _zstr

    # --- plot full gridded field ---
    if DEBUG_VW_PLOT \
            and _haar_debug_on(stream_name) \
            and _call_count % DEBUG_PLOT_EVERY_N == 0:

        import os
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as _plt_vw

        os.makedirs(DEBUG_OUT_DIR, exist_ok=True)

        for c in range(num_channels):
            t_np    = t_grid[sy:sy + ny, sx:sx + nx, c].detach().cpu().float().numpy()
            p_np    = p_grid[sy:sy + ny, sx:sx + nx, c].detach().cpu().float().numpy()
            diff_np = t_np - p_np

            t_plot,    _ext, _zstr = _apply_zoom_vw(t_np)
            p_plot,    _,    _     = _apply_zoom_vw(p_np)
            diff_plot, _,    _     = _apply_zoom_vw(diff_np)

            if t_plot.size == 0:
                continue

            p2,  p98 = _np_vw.percentile(t_plot,    2), _np_vw.percentile(t_plot,   98)
            d2,  d98 = _np_vw.percentile(diff_plot, 2), _np_vw.percentile(diff_plot, 98)
            dabs     = max(abs(d2), abs(d98), 1e-6)
            _ikw     = dict(origin='lower', aspect='auto',
                            interpolation='nearest', extent=_ext)

            fig, axes = _plt_vw.subplots(1, 3, figsize=(18, 5))
            im0 = axes[0].imshow(t_plot,    cmap='RdBu_r', vmin=p2,   vmax=p98,  **_ikw)
            axes[0].set_title(f'target  ch={c}  ({ny}x{nx})')
            axes[0].set_xlabel('longitude'); axes[0].set_ylabel('latitude')
            _plt_vw.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

            im1 = axes[1].imshow(p_plot,    cmap='RdBu_r', vmin=p2,   vmax=p98,  **_ikw)
            axes[1].set_title(f'pred  ch={c}')
            axes[1].set_xlabel('longitude')
            _plt_vw.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

            im2 = axes[2].imshow(diff_plot, cmap='bwr',    vmin=-dabs, vmax=dabs, **_ikw)
            axes[2].set_title(f'target-pred  ch={c}')
            axes[2].set_xlabel('longitude')
            _plt_vw.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

            for ax in axes:
                ax.grid(True, lw=0.3, alpha=0.3)

            _plt_vw.suptitle(
                f'global_haar_varweighted  stream={stream_name}  ch={c}  '
                f'call={_call_count}  grid=({ny}x{nx})  {_zstr}  '
                f'p2={p2:.3f}  p98={p98:.3f}',
                fontsize=10
            )
            _plt_vw.tight_layout()
            out_path = os.path.join(
                DEBUG_OUT_DIR,
                f'haar_vw_{stream_name}_grid_ch{c}_call{_call_count:06d}.png'
            )
            _plt_vw.savefig(out_path, dpi=120, bbox_inches='tight')
            _plt_vw.close(fig)
            print(f"[haar_varweighted grid] {stream_name} ch={c} "
                  f"call={_call_count} saved to {out_path}")

    # --- multi-level Haar per channel ---
    loss_chs = torch.zeros(num_channels, device=dev)

    for c in range(num_channels):
        t_field    = t_grid[:, :, c]
        p_field    = p_grid[:, :, c]
        level_loss = torch.tensor(0.0, device=dev)
        level_norm_loss = torch.tensor(0.0, device=dev)
        v_all = _valid_c(c).float()

        for lvl in range(num_levels):
            t_LL, t_LH, t_HL, t_HH = haar_2d(t_field)
            p_LL, p_LH, p_HL, p_HH = haar_2d(p_field)
            v_all = _haar_level_valid(v_all)

            # local variance of target at this level estimated from its own
            # detail coefficients — exact for orthonormal Haar, free to compute
            # shape: (ny/2^(lvl+1), nx/2^(lvl+1))
            local_var = (
                t_LH ** 2 + t_HL ** 2 + t_HH ** 2
            ).detach()   # detach: weight is a constant, not part of gradient

            # inverse variance weight — smooth regions (low var) get high weight
            if level_norm:
                s2 = _haar_level_s2(local_var, v_all)
                inv_var_weight = v_all / (local_var + var_weight_epsilon * s2)
            else:
                inv_var_weight = 1.0 / (local_var + var_weight_epsilon)

            # active mask: exclude cells where all detail bands are identical
#            _active_mask = (
#                (t_LH != p_LH) | (t_HL != p_HL) | (t_HH != p_HH)
#            )
            # to remove active_mask
            _active_mask = torch.ones_like(t_LH, dtype=torch.bool)
            _n_active = _active_mask.sum().clamp(min=1)

            if _n_active > 0:
                w     = inv_var_weight[_active_mask]
                w_sum = w.sum().clamp(min=1e-8)

                lh_loss = (((t_LH - p_LH) ** 2)[_active_mask] * w).sum() / w_sum
                hl_loss = (((t_HL - p_HL) ** 2)[_active_mask] * w).sum() / w_sum
                hh_loss = (((t_HH - p_HH) ** 2)[_active_mask] * w).sum() / w_sum

                # only count levels >= level_start (fine fabricated levels are
                # still traversed via the cascade, just not penalised). Default
                # level_start=0 counts every level, unchanged.
                if lvl >= level_start:
                    if level_norm:
                        level_norm_loss = level_norm_loss + (lh_loss + hl_loss + hh_loss) / (3.0 * s2)
                    else:
                        level_loss = level_loss + (lh_loss + hl_loss + hh_loss) / 3.0

                # ----------------------------------------------------------------
                # DEBUG: plot subbands and inverse variance weight
                # ----------------------------------------------------------------
                if DEBUG_VW_PLOT \
                        and _haar_debug_on(stream_name) \
                        and _call_count % DEBUG_PLOT_EVERY_N == 0:

                    import os
                    import matplotlib
                    matplotlib.use('Agg')
                    import matplotlib.pyplot as _plt_sb

                    os.makedirs(DEBUG_OUT_DIR, exist_ok=True)

                    _full_nr = t_LL.shape[0] * 2
                    _full_nc = t_LL.shape[1] * 2

                    def _zoom_sb(arr):
                        if not all(v is not None for v in [
                            DEBUG_ZOOM_LAT_MIN, DEBUG_ZOOM_LAT_MAX,
                            DEBUG_ZOOM_LON_MIN, DEBUG_ZOOM_LON_MAX,
                        ]):
                            return arr, None, 'full field', 'col', 'row'
                        _la = _np_vw.linspace(lat_min_v, lat_max_v, _full_nr)
                        _lo = _np_vw.linspace(lon_min_v, lon_max_v, _full_nc)
                        _r0s = max(0,
                               int(_np_vw.searchsorted(_la, DEBUG_ZOOM_LAT_MIN)) // 2)
                        _r1s = min(arr.shape[0],
                               int(_np_vw.searchsorted(_la, DEBUG_ZOOM_LAT_MAX)) // 2 + 1)
                        _c0s = max(0,
                               int(_np_vw.searchsorted(_lo, DEBUG_ZOOM_LON_MIN)) // 2)
                        _c1s = min(arr.shape[1],
                               int(_np_vw.searchsorted(_lo, DEBUG_ZOOM_LON_MAX)) // 2 + 1)
                        _ext = [DEBUG_ZOOM_LON_MIN, DEBUG_ZOOM_LON_MAX,
                                DEBUG_ZOOM_LAT_MIN, DEBUG_ZOOM_LAT_MAX]
                        _zs  = (f'zoom=[{DEBUG_ZOOM_LAT_MIN},{DEBUG_ZOOM_LAT_MAX}]N '
                                f'[{DEBUG_ZOOM_LON_MIN},{DEBUG_ZOOM_LON_MAX}]E')
                        return arr[_r0s:_r1s, _c0s:_c1s], _ext, _zs, \
                               'longitude', 'latitude'

                    subbands = {
                        'LL': (t_LL, p_LL),
                        'LH': (t_LH, p_LH),
                        'HL': (t_HL, p_HL),
                        'HH': (t_HH, p_HH),
                    }

                    # plot inverse variance weight map
                    ivw_np = inv_var_weight.detach().cpu().float().numpy()
                    ivw_plot, _ext_ivw, _zstr_ivw, _xl, _yl = _zoom_sb(ivw_np)
                    _ikw_ivw = dict(origin='lower', aspect='auto',
                                    interpolation='nearest')
                    if _ext_ivw is not None:
                        _ikw_ivw['extent'] = _ext_ivw

                    fig, ax = _plt_sb.subplots(1, 1, figsize=(8, 6))
                    im = ax.imshow(_np_vw.log10(ivw_plot + 1e-10),
                                   cmap='hot_r', **_ikw_ivw)
                    ax.set_title(
                        f'log10(inv_var_weight)  ch={c}  lvl={lvl}  '
                        f'eps={var_weight_epsilon}'
                    )
                    ax.set_xlabel(_xl); ax.set_ylabel(_yl)
                    _plt_sb.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                    ax.grid(True, lw=0.3, alpha=0.3)
                    _plt_sb.tight_layout()
                    out_path = os.path.join(
                        DEBUG_OUT_DIR,
                        f'haar_vw_{stream_name}_invvar'
                        f'_ch{c}_lvl{lvl}_call{_call_count:06d}.png'
                    )
                    _plt_sb.savefig(out_path, dpi=120, bbox_inches='tight')
                    _plt_sb.close(fig)
                    print(f"[haar_varweighted invvar] ch={c} lvl={lvl} "
                          f"saved to {out_path}")

                    # plot subbands
                    for band_name, (t_b, p_b) in subbands.items():
                        t_b_np   = t_b.detach().cpu().float().numpy()
                        p_b_np   = p_b.detach().cpu().float().numpy()
                        diff_b   = t_b_np - p_b_np

                        t_b_plot,   _ext_sb, _zstr_sb, _xl, _yl = _zoom_sb(t_b_np)
                        p_b_plot,   _,       _,        _,   _   = _zoom_sb(p_b_np)
                        diff_b_plot,_,       _,        _,   _   = _zoom_sb(diff_b)

                        if t_b_plot.size == 0:
                            continue

                        p2b,  p98b = (_np_vw.percentile(t_b_plot,   2),
                                      _np_vw.percentile(t_b_plot,  98))
                        d2b,  d98b = (_np_vw.percentile(diff_b_plot, 2),
                                      _np_vw.percentile(diff_b_plot, 98))
                        dabsb      = max(abs(d2b), abs(d98b), 1e-6)

                        _ikw_sb = dict(origin='lower', aspect='auto',
                                       interpolation='nearest')
                        if _ext_sb is not None:
                            _ikw_sb['extent'] = _ext_sb

                        fig, axes = _plt_sb.subplots(1, 3, figsize=(18, 5))

                        im0 = axes[0].imshow(t_b_plot,    cmap='RdBu_r',
                                             vmin=p2b,    vmax=p98b,   **_ikw_sb)
                        axes[0].set_title(f'target {band_name}  ch={c}  lvl={lvl}')
                        axes[0].set_xlabel(_xl); axes[0].set_ylabel(_yl)
                        _plt_sb.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

                        im1 = axes[1].imshow(p_b_plot,    cmap='RdBu_r',
                                             vmin=p2b,    vmax=p98b,   **_ikw_sb)
                        axes[1].set_title(f'pred {band_name}  ch={c}  lvl={lvl}')
                        axes[1].set_xlabel(_xl)
                        _plt_sb.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

                        im2 = axes[2].imshow(diff_b_plot, cmap='bwr',
                                             vmin=-dabsb, vmax=dabsb,  **_ikw_sb)
                        axes[2].set_title(f'target-pred {band_name}  ch={c}  lvl={lvl}')
                        axes[2].set_xlabel(_xl)
                        _plt_sb.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

                        for ax in axes:
                            ax.grid(True, lw=0.3, alpha=0.3)

                        _plt_sb.suptitle(
                            f'haar_varweighted subbands  stream={stream_name}  '
                            f'band={band_name}  ch={c}  lvl={lvl}  '
                            f'call={_call_count}  shape={t_b_plot.shape}  '
                            f'{_zstr_sb}  p2={p2b:.3f}  p98={p98b:.3f}',
                            fontsize=10
                        )
                        _plt_sb.tight_layout()
                        out_path = os.path.join(
                            DEBUG_OUT_DIR,
                            f'haar_vw_{stream_name}_subbands'
                            f'_ch{c}_lvl{lvl}_{band_name}'
                            f'_call{_call_count:06d}.png'
                        )
                        _plt_sb.savefig(out_path, dpi=120, bbox_inches='tight')
                        _plt_sb.close(fig)
                        print(f"[haar_varweighted subband] {stream_name} "
                              f"band={band_name} ch={c} lvl={lvl} "
                              f"shape={t_b_plot.shape} "
                              f"call={_call_count} saved to {out_path}")
                # ----------------------------------------------------------------
                # END DEBUG subbands
                # ----------------------------------------------------------------

            t_field = t_LL
            p_field = p_LL

        # normalise by the target field variance over IN-DOMAIN cells only.
        # Including the masked out-of-domain cells (which hold smeared edge
        # values) would bias this normaliser; restrict to valid_grid. Falls back
        # to the full-grid variance if for some reason nothing is valid.
        _tvals = t_grid[:, :, c]
        _vc = _valid_c(c)
        if bool(_vc.any()):
            field_var = _tvals[_vc].var().clamp(min=1e-8)
        else:
            field_var = _tvals.var().clamp(min=1e-8)
        _n_active_lvl = max(num_levels - level_start, 1)
        loss_chs[c] = level_loss / (_n_active_lvl * field_var)
        if level_norm:
            loss_chs[c] = loss_chs[c] + level_norm_loss / _n_active_lvl

    if weights_channels is not None:
        loss = torch.mean(loss_chs * weights_channels.to(dev))
    else:
        loss = torch.mean(loss_chs)

    return loss, loss_chs


def global_haar_ll_reshape_varweighted(
    target: torch.Tensor,
    pred: torch.Tensor,
    target_coords_raw: torch.Tensor,
    weights_channels: torch.Tensor | None,
    weights_points: torch.Tensor | None,
    template_path: str = "",
    num_levels: int = 3,
    var_weight_epsilon: float = 1e-3,
    stream_name: str = "",
    regrid_method: str = "nearest",
    var_weight_rel: float = 0.0,
    level_start: int = 0,
):
    """
    Global 2D Haar LL-only MSE with inverse-variance spatial weighting,
    using template-based regridding.

    Identical to global_haar_wavelet_reshape_varweighted in structure, but
    the loss is computed only on the LL (approximation) coefficients at each
    Haar level. This penalises errors in the spatially smoothed (low-frequency)
    component of the field at multiple scales:
      - level 0 LL: field averaged at 2x coarser resolution
      - level 1 LL: field averaged at 4x coarser resolution
      - level 2 LL: field averaged at 8x coarser resolution

    The inverse-variance weighting at each level uses the variance of the LL
    field entering that level, estimated as the local variance of the LL
    coefficients across a small neighbourhood. Since LL is a smooth field,
    the local variance is estimated from the detail coefficients at that level:
        local_var_ll[i,j] = t_LH[i,j]**2 + t_HL[i,j]**2 + t_HH[i,j]**2
    This is the same estimator as in global_haar_wavelet_reshape_varweighted
    and is exact for orthonormal Haar. Where the target LL is smooth (low
    local variance, e.g. sea), errors in the LL prediction are penalised more.

    Args:
        target              : (num_points, num_channels)
        pred                : (ens_size, num_points, num_channels)
        target_coords_raw   : (num_points, 2) — geographic (lat, lon) degrees
        weights_channels    : (num_channels,) or None
        weights_points      : unused
        template_path       : path to NetCDF template with 2D lat/lon
        num_levels          : number of Haar decomposition levels
        var_weight_epsilon  : floor for local variance to avoid division by
                              zero. Larger = more uniform weighting.
                              Default 1e-3 (normalised units).
        stream_name         : used for debug prints and plot filtering

    Returns:
        loss     : scalar
        loss_chs : (num_channels,) per-channel loss
    """
    import math as _math_ll
    import numpy as _np_ll

    num_points, num_channels = target.shape
    dev       = target.device
    pred_mean = pred.mean(0)

    # --- load and cache template output grid ---
    _grid_key  = f'_ll_template_grid_{template_path}'
    _shape_key = f'_ll_template_shape_{template_path}'

    template_grid = getattr(global_haar_ll_reshape_varweighted, _grid_key,  None)
    ny_nx         = getattr(global_haar_ll_reshape_varweighted, _shape_key, None)

    if template_grid is None:
        if not template_path:
            _key = f'_ll_no_template_reported_{stream_name}'
            if not getattr(global_haar_ll_reshape_varweighted, _key, False):
                setattr(global_haar_ll_reshape_varweighted, _key, True)
                print(
                    f"[global_haar_ll_reshape_varweighted] stream={stream_name} "
                    f"template_path is empty. Setting loss to zero."
                )
            return (
                torch.tensor(0.0, device=dev, requires_grad=True),
                torch.zeros(num_channels, device=dev),
            )

        try:
            if template_path.endswith(".npz"):
                import numpy as _np_npz
                _z = _np_npz.load(template_path)
                olat = _z["lat"]
                olon = _z["lon"]
                ny = int(_z["ny"])
                nx = int(_z["nx"])
            else:
                import xarray as _xr_vw
                template = _xr_vw.open_dataset(template_path)
                olat = template.latitude.values.flatten()
                olon = template.longitude.values.flatten()
                ny = len(template.y.values)
                nx = len(template.x.values)
                template.close()

            template_grid = _np_ll.stack([olat, olon], axis=1)
            setattr(global_haar_ll_reshape_varweighted, _grid_key,  template_grid)
            setattr(global_haar_ll_reshape_varweighted, _shape_key, (ny, nx))
            ny_nx = (ny, nx)

            print(
                f"[global_haar_ll_reshape_varweighted] stream={stream_name} "
                f"template loaded: grid=({ny}x{nx})  "
                f"n_output_points={ny*nx}"
            )

        except Exception as _e:
            _key = f'_ll_template_error_reported_{stream_name}'
            if not getattr(global_haar_ll_reshape_varweighted, _key, False):
                setattr(global_haar_ll_reshape_varweighted, _key, True)
                print(
                    f"[global_haar_ll_reshape_varweighted] stream={stream_name} "
                    f"failed to load template '{template_path}': {_e}. "
                    f"Setting loss to zero."
                )
            return (
                torch.tensor(0.0, device=dev, requires_grad=True),
                torch.zeros(num_channels, device=dev),
            )

    ny, nx = ny_nx

    # --- regrid scattered points onto template grid (shared helper) ---
    t_flat, p_flat, valid_cell, _empty = _reshape_regrid_to_grid(
        target, pred_mean, target_coords_raw, template_grid, ny, nx,
        num_channels, dev, regrid_method=regrid_method, stream_name=stream_name,
        _report_owner=global_haar_ll_reshape_varweighted,
    )
    if _empty:
        _key = f'_ll_empty_domain_reported_{stream_name}'
        if not getattr(global_haar_ll_reshape_varweighted, _key, False):
            setattr(global_haar_ll_reshape_varweighted, _key, True)
            print(
                f"[global_haar_ll_reshape_varweighted] stream={stream_name} no "
                f"template cell near any data point; check template_path vs domain. Loss=0."
            )
        return (
            torch.tensor(0.0, device=dev, requires_grad=True),
            torch.zeros(num_channels, device=dev),
        )

    t_grid_raw = t_flat.view(ny, nx, num_channels)
    p_grid_raw = p_flat.view(ny, nx, num_channels)

    # --- pad to next multiple of 2^num_levels ---
    factor = 2 ** num_levels
    ny_p   = int(_math_ll.ceil(ny / factor)) * factor
    nx_p   = int(_math_ll.ceil(nx / factor)) * factor

    if ny_p > ny or nx_p > nx:
        t_grid = torch.zeros(ny_p, nx_p, num_channels, device=dev)
        p_grid = torch.zeros(ny_p, nx_p, num_channels, device=dev)
        t_grid[:ny, :nx, :] = t_grid_raw
        p_grid[:ny, :nx, :] = p_grid_raw
    else:
        t_grid = t_grid_raw
        p_grid = p_grid_raw

    # --- debug parameters ---
    DEBUG_LL_PLOT      = HAAR_DEBUG_ENABLE
    DEBUG_PLOT_EVERY_N = HAAR_DEBUG_EVERY_N
    DEBUG_OUT_DIR      = HAAR_DEBUG_OUT_DIR
    DEBUG_ZOOM_LAT_MIN = DEBUG_ZOOM_LAT_MAX = DEBUG_ZOOM_LON_MIN = DEBUG_ZOOM_LON_MAX = None
    # or zoom:
    # DEBUG_ZOOM_LAT_MIN = 57.0
    # DEBUG_ZOOM_LAT_MAX = 62.0
    # DEBUG_ZOOM_LON_MIN = 4.0
    # DEBUG_ZOOM_LON_MAX = 12.0

    _counter_key = f'_global_haar_ll_call_count_{stream_name}'
    _call_count  = getattr(global_haar_ll_reshape_varweighted, _counter_key, 0)
    if _haar_debug_on(stream_name):
        setattr(global_haar_ll_reshape_varweighted, _counter_key, _call_count + 1)

    lat_min_v = float(template_grid[:, 0].min())
    lat_max_v = float(template_grid[:, 0].max())
    lon_min_v = float(template_grid[:, 1].min())
    lon_max_v = float(template_grid[:, 1].max())

    def _apply_zoom_ll(arr_2d):
        if not all(v is not None for v in [
            DEBUG_ZOOM_LAT_MIN, DEBUG_ZOOM_LAT_MAX,
            DEBUG_ZOOM_LON_MIN, DEBUG_ZOOM_LON_MAX,
        ]):
            return arr_2d, [lon_min_v, lon_max_v, lat_min_v, lat_max_v], 'full field'
        _lat_ax = _np_ll.linspace(lat_min_v, lat_max_v, arr_2d.shape[0])
        _lon_ax = _np_ll.linspace(lon_min_v, lon_max_v, arr_2d.shape[1])
        _r0 = max(0, int(_np_ll.searchsorted(_lat_ax, DEBUG_ZOOM_LAT_MIN)))
        _r1 = min(arr_2d.shape[0],
                  int(_np_ll.searchsorted(_lat_ax, DEBUG_ZOOM_LAT_MAX)) + 1)
        _c0 = max(0, int(_np_ll.searchsorted(_lon_ax, DEBUG_ZOOM_LON_MIN)))
        _c1 = min(arr_2d.shape[1],
                  int(_np_ll.searchsorted(_lon_ax, DEBUG_ZOOM_LON_MAX)) + 1)
        _zstr = (f'zoom=[{DEBUG_ZOOM_LAT_MIN},{DEBUG_ZOOM_LAT_MAX}]N '
                 f'[{DEBUG_ZOOM_LON_MIN},{DEBUG_ZOOM_LON_MAX}]E')
        return arr_2d[_r0:_r1, _c0:_c1], \
               [DEBUG_ZOOM_LON_MIN, DEBUG_ZOOM_LON_MAX,
                DEBUG_ZOOM_LAT_MIN, DEBUG_ZOOM_LAT_MAX], _zstr

    # --- plot full gridded field ---
    if DEBUG_LL_PLOT \
            and _haar_debug_on(stream_name) \
            and _call_count % DEBUG_PLOT_EVERY_N == 0:

        import os
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as _plt_ll

        os.makedirs(DEBUG_OUT_DIR, exist_ok=True)

        for c in range(num_channels):
            t_np    = t_grid[:ny, :nx, c].detach().cpu().float().numpy()
            p_np    = p_grid[:ny, :nx, c].detach().cpu().float().numpy()
            diff_np = t_np - p_np

            t_plot,    _ext, _zstr = _apply_zoom_ll(t_np)
            p_plot,    _,    _     = _apply_zoom_ll(p_np)
            diff_plot, _,    _     = _apply_zoom_ll(diff_np)

            if t_plot.size == 0:
                continue

            p2,  p98 = _np_ll.percentile(t_plot,    2), _np_ll.percentile(t_plot,   98)
            d2,  d98 = _np_ll.percentile(diff_plot, 2), _np_ll.percentile(diff_plot, 98)
            dabs     = max(abs(d2), abs(d98), 1e-6)
            _ikw     = dict(origin='lower', aspect='auto',
                            interpolation='nearest', extent=_ext)

            fig, axes = _plt_ll.subplots(1, 3, figsize=(18, 5))

            im0 = axes[0].imshow(t_plot,    cmap='RdBu_r', vmin=p2,   vmax=p98,  **_ikw)
            axes[0].set_title(f'target  ch={c}  ({ny}x{nx})')
            axes[0].set_xlabel('longitude'); axes[0].set_ylabel('latitude')
            _plt_ll.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

            im1 = axes[1].imshow(p_plot,    cmap='RdBu_r', vmin=p2,   vmax=p98,  **_ikw)
            axes[1].set_title(f'pred  ch={c}')
            axes[1].set_xlabel('longitude')
            _plt_ll.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

            im2 = axes[2].imshow(diff_plot, cmap='bwr',    vmin=-dabs, vmax=dabs, **_ikw)
            axes[2].set_title(f'target-pred  ch={c}')
            axes[2].set_xlabel('longitude')
            _plt_ll.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

            for ax in axes:
                ax.grid(True, lw=0.3, alpha=0.3)

            _plt_ll.suptitle(
                f'global_haar_ll_reshape_varweighted  stream={stream_name}  ch={c}  '
                f'call={_call_count}  grid=({ny}x{nx})  {_zstr}  '
                f'p2={p2:.3f}  p98={p98:.3f}',
                fontsize=10
            )
            _plt_ll.tight_layout()
            out_path = os.path.join(
                DEBUG_OUT_DIR,
                f'haar_ll_{stream_name}_grid_ch{c}_call{_call_count:06d}.png'
            )
            _plt_ll.savefig(out_path, dpi=120, bbox_inches='tight')
            _plt_ll.close(fig)
            print(f"[haar_ll grid] {stream_name} ch={c} "
                  f"call={_call_count} saved to {out_path}")

    # --- multi-level Haar LL-only loss per channel ---
    loss_chs = torch.zeros(num_channels, device=dev)

    for c in range(num_channels):
        t_field    = t_grid[:, :, c]
        p_field    = p_grid[:, :, c]
        level_loss = torch.tensor(0.0, device=dev)

        for lvl in range(num_levels):
            t_LL, t_LH, t_HL, t_HH = haar_2d(t_field)
            p_LL, p_LH, p_HL, p_HH = haar_2d(p_field)

            # local variance of target at this level estimated from detail
            # coefficients — exact for orthonormal Haar, free to compute
            # shape: (ny/2^(lvl+1), nx/2^(lvl+1))
            local_var = (
                t_LH ** 2 + t_HL ** 2 + t_HH ** 2
            ).detach()

            # Regularisation floor for the inverse-variance weight.
            #
            # A fixed absolute `var_weight_epsilon` does not adapt to the per-level
            # variance scale (local_var grows with level: coarser averaging carries
            # more detail variance). At the default 1e-3 this lets a handful of
            # near-zero-variance cells dominate an entire level — measured as an
            # effective participation of ~28/576 cells at level 1 — so the loss and
            # its gradient collapse onto a few flat patches.
            #
            # `var_weight_rel` (>0) switches to a RELATIVE floor scaled to the median
            # positive local variance at THIS level, which regularises proportionally
            # at every level and cannot collapse. The absolute epsilon is retained as
            # a hard backstop via max(). var_weight_rel == 0.0 reproduces the original
            # fixed-epsilon behaviour exactly (bit-identical).
            if var_weight_rel > 0.0:
                _pos = local_var[local_var > 0]
                _scale = _pos.median() if _pos.numel() > 0 else local_var.new_tensor(1.0)
                _eps_eff = torch.clamp(var_weight_rel * _scale, min=var_weight_epsilon)
            else:
                _eps_eff = var_weight_epsilon

            # inverse variance weight — smooth regions get high weight
            inv_var_weight = 1.0 / (local_var + _eps_eff)

            # weighted MSE on LL coefficients only
            w     = inv_var_weight
            w_sum = w.sum().clamp(min=1e-8)
            ll_loss = ((t_LL - p_LL) ** 2 * w).sum() / w_sum

            # Only accumulate loss for levels >= level_start. Lower levels are
            # still traversed (the cascade below advances t_field/p_field), but
            # their loss is not counted. This lets a COARSE stream (e.g. ERA5,
            # ~100 km) skip the fine levels that are pure interpolation artefact
            # on the fine template grid and constrain only the scales it actually
            # resolves. level_start=0 (default) counts every level, unchanged.
            if lvl >= level_start:
                level_loss = level_loss + ll_loss

            # ----------------------------------------------------------------
            # DEBUG: plot LL subband and inverse variance weight for NORA3
            # ----------------------------------------------------------------
            if DEBUG_LL_PLOT \
                    and _haar_debug_on(stream_name) \
                    and _call_count % DEBUG_PLOT_EVERY_N == 0:

                import os
                import matplotlib
                matplotlib.use('Agg')
                import matplotlib.pyplot as _plt_sb

                os.makedirs(DEBUG_OUT_DIR, exist_ok=True)

                _full_nr = t_LL.shape[0] * 2
                _full_nc = t_LL.shape[1] * 2

                def _zoom_sb_ll(arr):
                    if not all(v is not None for v in [
                        DEBUG_ZOOM_LAT_MIN, DEBUG_ZOOM_LAT_MAX,
                        DEBUG_ZOOM_LON_MIN, DEBUG_ZOOM_LON_MAX,
                    ]):
                        return arr, None, 'full field', 'col', 'row'
                    _la = _np_ll.linspace(lat_min_v, lat_max_v, _full_nr)
                    _lo = _np_ll.linspace(lon_min_v, lon_max_v, _full_nc)
                    _r0s = max(0,
                           int(_np_ll.searchsorted(_la, DEBUG_ZOOM_LAT_MIN)) // 2)
                    _r1s = min(arr.shape[0],
                           int(_np_ll.searchsorted(_la, DEBUG_ZOOM_LAT_MAX)) // 2 + 1)
                    _c0s = max(0,
                           int(_np_ll.searchsorted(_lo, DEBUG_ZOOM_LON_MIN)) // 2)
                    _c1s = min(arr.shape[1],
                           int(_np_ll.searchsorted(_lo, DEBUG_ZOOM_LON_MAX)) // 2 + 1)
                    _ext = [DEBUG_ZOOM_LON_MIN, DEBUG_ZOOM_LON_MAX,
                            DEBUG_ZOOM_LAT_MIN, DEBUG_ZOOM_LAT_MAX]
                    _zs  = (f'zoom=[{DEBUG_ZOOM_LAT_MIN},{DEBUG_ZOOM_LAT_MAX}]N '
                            f'[{DEBUG_ZOOM_LON_MIN},{DEBUG_ZOOM_LON_MAX}]E')
                    return arr[_r0s:_r1s, _c0s:_c1s], _ext, _zs, \
                           'longitude', 'latitude'

                # --- plot LL: target, pred, diff ---
                t_ll_np  = t_LL.detach().cpu().float().numpy()
                p_ll_np  = p_LL.detach().cpu().float().numpy()
                diff_ll  = t_ll_np - p_ll_np

                t_ll_plot,   _ext_ll, _zstr_ll, _xl, _yl = _zoom_sb_ll(t_ll_np)
                p_ll_plot,   _,       _,        _,   _   = _zoom_sb_ll(p_ll_np)
                diff_ll_plot,_,       _,        _,   _   = _zoom_sb_ll(diff_ll)

                if t_ll_plot.size > 0:
                    p2b,  p98b = (_np_ll.percentile(t_ll_plot,   2),
                                  _np_ll.percentile(t_ll_plot,  98))
                    d2b,  d98b = (_np_ll.percentile(diff_ll_plot, 2),
                                  _np_ll.percentile(diff_ll_plot, 98))
                    dabsb      = max(abs(d2b), abs(d98b), 1e-6)

                    _ikw_ll = dict(origin='lower', aspect='auto',
                                   interpolation='nearest')
                    if _ext_ll is not None:
                        _ikw_ll['extent'] = _ext_ll

                    fig, axes = _plt_sb.subplots(1, 3, figsize=(18, 5))

                    im0 = axes[0].imshow(t_ll_plot,    cmap='RdBu_r',
                                         vmin=p2b,     vmax=p98b,    **_ikw_ll)
                    axes[0].set_title(f'target LL  ch={c}  lvl={lvl}  '
                                      f'shape={t_ll_plot.shape}')
                    axes[0].set_xlabel(_xl); axes[0].set_ylabel(_yl)
                    _plt_sb.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

                    im1 = axes[1].imshow(p_ll_plot,    cmap='RdBu_r',
                                         vmin=p2b,     vmax=p98b,    **_ikw_ll)
                    axes[1].set_title(f'pred LL  ch={c}  lvl={lvl}')
                    axes[1].set_xlabel(_xl)
                    _plt_sb.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

                    im2 = axes[2].imshow(diff_ll_plot, cmap='bwr',
                                         vmin=-dabsb,  vmax=dabsb,   **_ikw_ll)
                    axes[2].set_title(f'target-pred LL  ch={c}  lvl={lvl}  '
                                      f'll_loss={ll_loss.item():.6f}')
                    axes[2].set_xlabel(_xl)
                    _plt_sb.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

                    for ax in axes:
                        ax.grid(True, lw=0.3, alpha=0.3)

                    _plt_sb.suptitle(
                        f'global_haar_ll_reshape_varweighted  stream={stream_name}  '
                        f'ch={c}  lvl={lvl}  '
                        f'call={_call_count}  shape={t_ll_plot.shape}  '
                        f'{_zstr_ll}  p2={p2b:.3f}  p98={p98b:.3f}  '
                        f'll_loss={ll_loss.item():.6f}',
                        fontsize=10
                    )
                    _plt_sb.tight_layout()
                    out_path = os.path.join(
                        DEBUG_OUT_DIR,
                        f'haar_ll_{stream_name}_LL'
                        f'_ch{c}_lvl{lvl}_call{_call_count:06d}.png'
                    )
                    _plt_sb.savefig(out_path, dpi=120, bbox_inches='tight')
                    _plt_sb.close(fig)
                    print(f"[haar_ll LL] {stream_name} ch={c} lvl={lvl} "
                          f"shape={t_ll_plot.shape} "
                          f"ll_loss={ll_loss.item():.6f} "
                          f"call={_call_count} saved to {out_path}")

                # --- plot inverse variance weight map ---
                ivw_np               = inv_var_weight.detach().cpu().float().numpy()
                ivw_plot, _ext_ivw, _zstr_ivw, _xl_ivw, _yl_ivw = _zoom_sb_ll(ivw_np)

                if ivw_plot.size > 0:
                    _ikw_ivw = dict(origin='lower', aspect='auto',
                                    interpolation='nearest')
                    if _ext_ivw is not None:
                        _ikw_ivw['extent'] = _ext_ivw

                    fig, ax = _plt_sb.subplots(1, 1, figsize=(8, 6))
                    im = ax.imshow(_np_ll.log10(ivw_plot + 1e-10),
                                   cmap='hot_r', **_ikw_ivw)
                    ax.set_title(
                        f'log10(inv_var_weight)  ch={c}  lvl={lvl}  '
                        f'eps={var_weight_epsilon}'
                    )
                    ax.set_xlabel(_xl_ivw); ax.set_ylabel(_yl_ivw)
                    _plt_sb.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                    ax.grid(True, lw=0.3, alpha=0.3)
                    _plt_sb.tight_layout()
                    out_path = os.path.join(
                        DEBUG_OUT_DIR,
                        f'haar_ll_{stream_name}_invvar'
                        f'_ch{c}_lvl{lvl}_call{_call_count:06d}.png'
                    )
                    _plt_sb.savefig(out_path, dpi=120, bbox_inches='tight')
                    _plt_sb.close(fig)
                    print(f"[haar_ll invvar] {stream_name} ch={c} lvl={lvl} "
                          f"saved to {out_path}")
            # ----------------------------------------------------------------
            # END DEBUG
            # ----------------------------------------------------------------

            # recurse into LL for next level
            t_field = t_LL
            p_field = p_LL

        # normalise by number of ACTIVE levels and spatial variance of target
        field_var    = t_grid[:, :, c].var().clamp(min=1e-8)
        _n_active = max(num_levels - level_start, 1)
        loss_chs[c] = level_loss / (_n_active * field_var)

    if weights_channels is not None:
        loss = torch.mean(loss_chs * weights_channels.to(dev))
    else:
        loss = torch.mean(loss_chs)

    return loss, loss_chs

def _haar_level_valid(v: torch.Tensor) -> torch.Tensor:
    """
    Validity of the Haar coefficients of the next level, from the validity v (1 = valid
    cell, 0 = invalid or padding; shape (..., H, W), H and W even) of the current level:
    1 where the whole 2x2 block is valid. Used with level_norm for the statistics s_l and
    to keep only fully valid positions in the weighted means. A block that straddles the
    edge of the valid cells is left out: there the members are set equal to the target
    (invalid cells) or both are 0 (padding), so the error field jumps to 0 at the edge and
    the block would show a fine-scale "error" made by the masking, not by the members.
    """
    a, b = v[..., 0::2, 0::2], v[..., 0::2, 1::2]
    c, d = v[..., 1::2, 0::2], v[..., 1::2, 1::2]
    return torch.minimum(torch.minimum(a, b), torch.minimum(c, d))


def _haar_level_s2(local_var: torch.Tensor, v_all: torch.Tensor) -> torch.Tensor:
    """
    s_l**2: mean square of the target detail coefficients at one level, per channel,
    over fully valid positions. local_var = t_LH**2 + t_HL**2 + t_HH**2, shape (C, h, w)
    (or (h, w)); v_all with the same shape. Returns shape (C,) (or a scalar), floored.
    No gradient (target only).
    """
    num = (local_var * v_all).sum(dim=(-2, -1))
    den = 3.0 * v_all.sum(dim=(-2, -1))
    s2 = torch.where(den > 0, num / den.clamp(min=1.0), torch.zeros_like(num))
    return s2.detach().clamp(min=1e-12)


def _crps_pointwise_mixed(target: torch.Tensor, preds: torch.Tensor, alpha: float) -> torch.Tensor:
    """
    Per-point ensemble CRPS with a mixed spread normalisation.

        CRPS = mean_i |x_i - y| - c * sum_{i<j} |x_i - x_j|
        c    = alpha / (E (E-1)) + (1 - alpha) / E**2

    alpha = 1: fair CRPS (unbiased, Ferro 2014; same as crps_kernel_pointwise(fair=True)).
    alpha = 0: standard CRPS.
    0 < alpha < 1: "almost fair" CRPS (as in AIFS-CRPS), avoids the degenerate
    solutions of the pure fair score for small ensembles.

    target : (*T)      preds : (E, *T)      returns : (*T)
    """
    ens_size = preds.shape[0]
    skill = torch.mean(torch.abs(preds - target.unsqueeze(0)), dim=0)
    if ens_size == 1:
        return skill
    c_e = alpha / (ens_size * (ens_size - 1)) + (1.0 - alpha) / (ens_size**2)
    spread = torch.zeros_like(skill)
    for i in range(ens_size - 1):  # loop over members: bounded memory
        spread = spread + torch.sum(torch.abs(preds[i].unsqueeze(0) - preds[i + 1 :]), dim=0)
    return skill - c_e * spread


def _gaussian_kernel_1d(sigma: float, dev, dtype=torch.float32) -> torch.Tensor:
    """Normalised 1-D Gaussian kernel, standard deviation `sigma` (grid points), radius
    ceil(3 sigma)."""
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = torch.arange(-radius, radius + 1, device=dev, dtype=dtype)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _gaussian_blur_2d(f: torch.Tensor, sigma: float) -> torch.Tensor:
    """
    Gaussian blur of the last two dims of f (any leading dims), as two 1-D convolutions,
    zero outside the grid. Linear: gradients flow through it.
    """
    shape = f.shape
    H, W = shape[-2], shape[-1]
    k = _gaussian_kernel_1d(sigma, f.device, f.dtype)
    r = (k.numel() - 1) // 2
    x = f.reshape(-1, 1, H, W)
    x = F.conv2d(x, k.view(1, 1, 1, -1), padding=(0, r))
    x = F.conv2d(x, k.view(1, 1, -1, 1), padding=(r, 0))
    return x.reshape(shape)


def global_smooth_crps(
    target: torch.Tensor,
    pred: torch.Tensor,
    target_coords_raw: torch.Tensor,
    weights_channels: torch.Tensor | None,
    weights_points: torch.Tensor | None,
    template_path: str = "",
    sigma_km: float = 25.0,
    grid_km: float = 2.5,
    crps_alpha: float = 0.95,
    fair: bool = True,
    min_coverage: float = 0.5,
    regrid_method: str = "nearest",
    stream_name: str = "",
):
    """
    CRPS of Gaussian-smoothed fields: every member is compared with the target after both
    are smoothed with the same Gaussian (standard deviation sigma_km). Scores the large
    scales of every member without any block lattice (replaces the block-mean term
    member_ll_mse_weight of the Haar CRPS, whose 2^L x 2^L block means pushed block-wise
    corrections). A proper score: it rewards members that agree with the target at the
    large scale and also honest spread there.

    Steps (per channel):
      1. regrid target and members to the template grid (shared helper, as the Haar
         losses); NaN targets -> 0 in target and members; members := target on invalid
         cells (no nearby data point, or NaN target)
      2. normalised smoothing with the valid mask v (no edge or hole artefacts):
             S[f] = G * (v f) / G * v,   G = Gaussian with sigma = sigma_km / grid_km points
      3. pointwise CRPS (almost fair, crps_alpha) between S[members] and S[target], on the
         cells that are valid and well covered (G * v >= min_coverage)
      4. mean over those cells, divided by the standard deviation of S[target] over the
         same cells (dimensionless, like level_norm)

    Args:
        target          : (num_points, num_channels)
        pred            : (ens_size, num_points, num_channels); one member -> absolute error
        sigma_km        : standard deviation of the Gaussian, km (25 km ~ the spread of a
                          box of 80 km)
        grid_km         : spacing of the template grid, km (CARRA2: 2.5)
        crps_alpha      : 1 = fair CRPS, < 1 almost fair (fair=False -> standard CRPS)
        min_coverage    : minimum smoothed valid fraction G * v of a scored cell
    Returns:
        loss     : scalar
        loss_chs : (num_channels,)
    """
    _self = global_smooth_crps
    if pred.dim() == 2:
        pred = pred.unsqueeze(0)
    num_points, C = target.shape
    E = pred.shape[0]
    dev = target.device
    alpha = float(crps_alpha) if (fair and E > 1) else 0.0

    nan_t = torch.isnan(target)
    tgt = torch.where(nan_t, torch.zeros_like(target), target).float()
    prd = torch.where(nan_t.unsqueeze(0), torch.zeros_like(pred), pred).float()

    def _zero():
        return prd.sum() * 0.0, torch.zeros(C, device=dev)

    template_grid, ny_nx = _load_haar_template(_self, template_path, stream_name, "smooth")
    if template_grid is None:
        return _zero()
    ny, nx = ny_nx

    nan_ind = nan_t.float()
    p_cols = prd.permute(1, 0, 2).reshape(num_points, E * C)
    t_cols = tgt.repeat(1, E)
    t_flat, p_flat, valid_cell, empty = _reshape_regrid_to_grid(
        torch.cat([t_cols, nan_ind], dim=1),
        torch.cat([p_cols, nan_ind], dim=1),
        target_coords_raw, template_grid, ny, nx, E * C + C, dev,
        regrid_method=regrid_method, stream_name=stream_name, _report_owner=_self,
    )
    if empty:
        return _zero()

    t_g = t_flat[:, :C].reshape(ny, nx, C).permute(2, 0, 1)                # (C,ny,nx)
    p_g = p_flat[:, : E * C].reshape(ny, nx, E, C).permute(2, 3, 0, 1)     # (E,C,ny,nx)
    nan_g = t_flat[:, E * C:].reshape(ny, nx, C).permute(2, 0, 1) > 0      # (C,ny,nx)
    valid = valid_cell.view(1, ny, nx) & ~nan_g                            # (C,ny,nx)
    p_g = torch.where(valid.unsqueeze(0), p_g, t_g.detach().unsqueeze(0))
    v = valid.float()

    sigma = float(sigma_km) / float(grid_km)
    den = _gaussian_blur_2d(v, sigma)                                       # (C,ny,nx)
    den_safe = den.clamp(min=1e-6)
    s_t = _gaussian_blur_2d(t_g * v, sigma) / den_safe                      # (C,ny,nx)
    s_p = _gaussian_blur_2d(p_g * v.unsqueeze(0), sigma) / den_safe.unsqueeze(0)

    m = (valid & (den >= min_coverage)).float()                             # scored cells
    n = m.sum(dim=(1, 2))                                                   # (C,)
    crps = _crps_pointwise_mixed(s_t, s_p, alpha)                           # (C,ny,nx)
    mean_crps = (crps * m).sum(dim=(1, 2)) / n.clamp(min=1.0)
    # typical size of the smoothed target (no gradient: target only)
    with torch.no_grad():
        mu = (s_t * m).sum(dim=(1, 2)) / n.clamp(min=1.0)
        var = (((s_t - mu.view(C, 1, 1)) ** 2) * m).sum(dim=(1, 2)) / (n - 1).clamp(min=1.0)
        scale = var.sqrt().clamp(min=1e-6)
    loss_chs = torch.where(n > 1, mean_crps / scale, torch.zeros_like(mean_crps))

    if weights_channels is not None:
        loss = torch.mean(loss_chs * weights_channels.to(dev))
    else:
        loss = torch.mean(loss_chs)
    return loss, loss_chs


def global_haar_wavelet_reshape_varweighted_crps(
    target: torch.Tensor,
    pred: torch.Tensor,
    target_coords_raw: torch.Tensor,
    weights_channels: torch.Tensor | None,
    weights_points: torch.Tensor | None,
    template_path: str = "",
    detail_weight: float = 2.0,  # accepted for interface parity; unused (as in the MSE variant)
    num_levels: int = 3,
    var_weight_epsilon: float = 1e-3,
    fair: bool = True,
    normalization: str = "std",  # "std" | "var" | "none"
    ll_weight: float = 0.0,
    stream_name: str = "",
    regrid_method: str = "nearest",
    level_start: int = 0,
    level_weights: list | None = None,
    member_ll_mse_weight: float = 0.0,
    crps_alpha: float = 1.0,
    haar_random_shift: bool = False,
    level_norm: bool = False,
    diag_bands: bool = False,
    haar_random_rotation: float = 0.0,
):
    """
    Global 2D Haar wavelet kernel CRPS with inverse-variance spatial weighting.

    For every Haar level and detail band (LH, HL, HH) the ensemble CRPS is computed
    per coefficient and weighted by the inverse local target variance (as in the MSE
    variant). This checks the ensemble spread scale by scale: CRPS on the detail
    coefficients asks the members to have the right amount of structure at each scale,
    not only the right values point by point.

    Compared with the first version:
      * regridding uses the shared cached geometry (_reshape_regrid_to_grid), so the
        nearest-neighbour index over ~1e6 points is no longer rebuilt at every call,
        and template cells with no nearby data point are loss-neutral (domain crop);
      * .npz templates are supported (shared _load_haar_template);
      * all channels are processed at once (no Python loop over channels);
      * NaN targets are masked (loss-neutral);
      * the normaliser uses valid cells only (as the MSE variant).
    With level_start=0, level_weights=None, member_ll_mse_weight=0, crps_alpha=1 and a
    template fully covered by the data with no padding, the result equals the first
    version.

    Args:
        target              : (num_points, num_channels)
        pred                : (ens_size, num_points, num_channels); with ens_size = 1 the
                              standard CRPS (absolute error) is used
        target_coords_raw   : (num_points, 2) geographic (lat, lon) degrees
        weights_channels    : (num_channels,) or None
        weights_points      : unused
        template_path       : .npz (lat, lon, ny, nx) or NetCDF template
        num_levels          : number of Haar levels (level 0 = finest)
        var_weight_epsilon  : floor for the local target variance
        fair                : False -> standard CRPS (crps_alpha ignored)
        normalization       : per-channel scaling: "std" (default), "var" or "none"
        ll_weight           : weight of a CRPS on the coarsest approximation band
        regrid_method       : "nearest" (default) or "linear"
        level_start         : levels < level_start are skipped (0 = all levels)
        level_weights       : optional list (len num_levels) of per-level weights,
                              e.g. [2, 1.5, 1] to stress the finest scales
        member_ll_mse_weight: weight of an MSE between EACH member's block means at the
                              coarsest level (2**num_levels points) and the target's,
                              divided by the target variance. Asks every member to
                              agree with the target at the large scale.
        crps_alpha          : 1 = fair CRPS, <1 = "almost fair" mix with the standard CRPS
        haar_random_shift   : random offset of the Haar block lattice in training
                              (see _haar_grid_offset)
        level_norm          : divide every level by s_l, the RMS of the target detail
                              coefficients at that level (per sample and channel, over
                              valid positions), and use var_weight_epsilon * s_l**2 in
                              the weights. Puts all levels on the same footing (without
                              it the coarsest levels dominate). The level losses are then
                              dimensionless, so `normalization` is not applied to them;
                              only fully valid positions enter the weighted means (see
                              _haar_level_valid).
        diag_bands          : also score the two diagonal bands D+ = (LH + HL)/sqrt(2) and
                              D- = (LH - HL)/sqrt(2) (the axis bands rotated by 45 degrees;
                              per 2x2 block the change along one grid diagonal and along the
                              other). The axis bands cannot tell a pattern along one diagonal
                              from one along the other (it only shows in the joint sign of LH
                              and HL, which a per-coefficient CRPS does not see); D+ and D-
                              do. The level loss is then the mean over 5 bands instead of 3.
        haar_random_rotation: probability per training step of rotating target and members
                              by a random angle in [0, 90) degrees (bilinear) before the Haar
                              transform (see _haar_rotation_angle, _rotate_grids). Makes the
                              loss see every orientation over the steps. 0 = off; never in
                              validation.

    Returns:
        loss     : scalar
        loss_chs : (num_channels,) per-channel loss
    """
    _self = global_haar_wavelet_reshape_varweighted_crps
    if pred.dim() == 2:
        pred = pred.unsqueeze(0)
    num_points, num_channels = target.shape
    dev = target.device
    ens_size = pred.shape[0]
    C, E = num_channels, ens_size
    assert normalization in ("std", "var", "none")
    alpha = float(crps_alpha) if fair else 0.0
    if ens_size == 1:
        # one member: the fair CRPS is undefined; use the standard CRPS (= absolute error)
        alpha = 0.0
        _key = f"_vwc_single_member_reported_{stream_name}"
        if not getattr(_self, _key, False):
            setattr(_self, _key, True)
            print(f"[global_haar_varweighted_crps] stream={stream_name}: one member only, "
                  f"standard CRPS (absolute error) is used")

    # NaN in target -> 0 in both, remembered as an invalid-cell indicator
    nan_t = torch.isnan(target)
    tgt = torch.where(nan_t, torch.zeros_like(target), target).float()
    prd = torch.where(nan_t.unsqueeze(0), torch.zeros_like(pred), pred).float()

    def _zero():
        # zero loss that stays attached to the graph (safe for FSDP / backward)
        return prd.sum() * 0.0, torch.zeros(C, device=dev)

    template_grid, ny_nx = _load_haar_template(_self, template_path, stream_name, "vwc")
    if template_grid is None:
        return _zero()
    ny, nx = ny_nx

    # --- regrid target and every member in one call (cached geometry) ---
    # columns ordered (member, channel); the target is tiled to the same layout so the
    # helper's out-of-domain handling (pred := target there) lines up column by column.
    nan_ind = nan_t.float()
    p_cols = prd.permute(1, 0, 2).reshape(num_points, E * C)
    t_cols = tgt.repeat(1, E)
    t_flat, p_flat, valid_cell, empty = _reshape_regrid_to_grid(
        torch.cat([t_cols, nan_ind], dim=1),
        torch.cat([p_cols, nan_ind], dim=1),
        target_coords_raw, template_grid, ny, nx, E * C + C, dev,
        regrid_method=regrid_method, stream_name=stream_name, _report_owner=_self,
    )
    if empty:
        _key = f"_vwc_empty_domain_reported_{stream_name}"
        if not getattr(_self, _key, False):
            setattr(_self, _key, True)
            print(
                f"[global_haar_varweighted_crps] stream={stream_name} no template cell "
                f"near any data point; check template_path vs domain. Loss=0."
            )
        return _zero()

    t_g = t_flat[:, :C].reshape(ny, nx, C).permute(2, 0, 1)                # (C,ny,nx)
    p_g = p_flat[:, : E * C].reshape(ny, nx, E, C).permute(2, 3, 0, 1)     # (E,C,ny,nx)
    nan_g = t_flat[:, E * C :].reshape(ny, nx, C).permute(2, 0, 1) > 0     # (C,ny,nx)
    valid = valid_cell.view(1, ny, nx) & ~nan_g                            # (C,ny,nx)
    # invalid cells: every member equals the target -> CRPS contribution exactly 0
    p_g = torch.where(valid.unsqueeze(0), p_g, t_g.detach().unsqueeze(0))

    # per-channel normaliser from the valid target cells (before any padding)
    n_valid = valid.sum(dim=(1, 2)).clamp(min=2).float()                    # (C,)
    vmask = valid.float()
    t_mean = (t_g * vmask).sum(dim=(1, 2)) / n_valid
    t_var = (((t_g - t_mean.view(C, 1, 1)) ** 2) * vmask).sum(dim=(1, 2)) / (n_valid - 1)
    t_var = t_var.clamp(min=1e-8)

    # --- random rotation (training, optional): same rotation for target and members ---
    theta = _haar_rotation_angle(float(haar_random_rotation), _self, stream_name)
    if theta is not None:
        (t_g, p_g), valid = _rotate_grids([t_g, p_g], valid, theta)
        ny, nx = t_g.shape[-2], t_g.shape[-1]
        # rotated invalid cells (outside the grid, or built from an invalid cell): every
        # member equals the target -> loss-neutral, as above
        p_g = torch.where(valid.unsqueeze(0), p_g, t_g.detach().unsqueeze(0))

    # --- offset (training, optional) and pad to a multiple of 2**num_levels ---
    # zeros in both target and members: loss-neutral
    factor = 2**num_levels
    sy, sx = _haar_grid_offset(factor, haar_random_shift, _self, stream_name)
    ny_p = int(math.ceil((ny + sy) / factor)) * factor
    nx_p = int(math.ceil((nx + sx) / factor)) * factor
    vmask_p = valid.float()
    if ny_p > ny or nx_p > nx:
        pad4 = (sx, nx_p - nx - sx, sy, ny_p - ny - sy)
        t_g = F.pad(t_g, pad4)
        p_g = F.pad(p_g, pad4)
        vmask_p = F.pad(vmask_p, pad4)

    if level_weights is None:
        lw = [1.0] * num_levels
    else:
        lw = [float(v) for v in level_weights]
        assert len(lw) == num_levels, (
            f"level_weights has {len(lw)} entries, num_levels is {num_levels}"
        )
    w_used = sum(lw[lvl] for lvl in range(num_levels) if lvl >= level_start)
    w_used = max(w_used, 1e-8)

    t_field, p_field = t_g, p_g
    v_all = vmask_p                                      # (C,ny_p,nx_p) 1 = valid cell
    level_loss = torch.zeros(C, device=dev)
    level_norm_loss = torch.zeros(C, device=dev)
    for lvl in range(num_levels):
        t_LL, t_LH, t_HL, t_HH = haar_2d(t_field)     # (C,h,w)
        p_LL, p_LH, p_HL, p_HH = haar_2d(p_field)     # (E,C,h,w)
        v_all = _haar_level_valid(v_all)
        if lvl >= level_start and lw[lvl] != 0.0:
            local_var = (t_LH**2 + t_HL**2 + t_HH**2).detach()
            if level_norm:
                s2 = _haar_level_s2(local_var, v_all)                       # (C,)
                inv_var_weight = v_all / (local_var + var_weight_epsilon * s2.view(C, 1, 1))
            else:
                inv_var_weight = 1.0 / (local_var + var_weight_epsilon)
            w_sum = inv_var_weight.sum(dim=(1, 2)).clamp(min=1e-8)          # (C,)
            bands = [(t_LH, p_LH), (t_HL, p_HL), (t_HH, p_HH)]
            if diag_bands:
                r2 = 2 ** -0.5
                bands += [((t_LH + t_HL) * r2, (p_LH + p_HL) * r2),
                          ((t_LH - t_HL) * r2, (p_LH - p_HL) * r2)]
            n_bands = float(len(bands))
            band = 0.0
            for t_b, p_b in bands:
                band = band + (
                    _crps_pointwise_mixed(t_b, p_b, alpha) * inv_var_weight
                ).sum(dim=(1, 2)) / w_sum
            if level_norm:
                level_norm_loss = level_norm_loss + lw[lvl] * band / (n_bands * s2.sqrt())
            else:
                level_loss = level_loss + lw[lvl] * band / n_bands
        t_field, p_field = t_LL, p_LL

    # optional CRPS on the coarsest approximation band (large-scale content)
    if ll_weight > 0.0:
        ll_loss = _crps_pointwise_mixed(t_field, p_field, alpha).mean(dim=(1, 2))
        level_loss = level_loss + ll_weight * ll_loss

    if normalization == "std":
        denom = t_var.sqrt()
    elif normalization == "var":
        denom = t_var
    else:
        denom = torch.ones(C, device=dev)
    loss_chs = level_loss / (w_used * denom)
    if level_norm:
        # dimensionless already (each level divided by s_l): no per-channel normaliser
        loss_chs = loss_chs + level_norm_loss / w_used

    # optional per-member MSE of the coarse block means (orthonormal Haar: LL / 2**L)
    if member_ll_mse_weight > 0.0:
        scale = 1.0 / factor
        mse_ll = ((p_field - t_field.unsqueeze(0)) * scale).pow(2).mean(dim=(0, 2, 3))
        loss_chs = loss_chs + member_ll_mse_weight * mse_ll / t_var

    if weights_channels is not None:
        loss = torch.mean(loss_chs * weights_channels.to(dev))
    else:
        loss = torch.mean(loss_chs)
    return loss, loss_chs


##############################################
# Haar energy-matching loss (additional term)
##############################################
def _load_haar_template(owner, template_path: str, stream_name: str, tag: str):
    """
    Load and cache the template output grid on `owner` (a function object).

    Returns (template_grid, (ny, nx)) with template_grid of shape (ny*nx, 2)
    holding (lat, lon) in C order, or (None, None) if the template is missing
    or cannot be read (reported once per stream).
    Supports .npz (keys lat, lon, ny, nx) and NetCDF (latitude, longitude, y, x).
    """
    grid_key = f"_{tag}_template_grid_{template_path}"
    shape_key = f"_{tag}_template_shape_{template_path}"
    template_grid = getattr(owner, grid_key, None)
    if template_grid is not None:
        return template_grid, getattr(owner, shape_key)

    if not template_path:
        msg = "template_path is empty"
    else:
        try:
            if template_path.endswith(".npz"):
                _z = np.load(template_path)
                olat, olon = _z["lat"], _z["lon"]
                ny, nx = int(_z["ny"]), int(_z["nx"])
            else:
                import xarray as _xr

                with _xr.open_dataset(template_path) as _ds:
                    olat = _ds.latitude.values
                    olon = _ds.longitude.values
                    ny = len(_ds.y.values)
                    nx = len(_ds.x.values)
            template_grid = np.stack(
                [np.asarray(olat).ravel(), np.asarray(olon).ravel()], axis=1
            )
            setattr(owner, grid_key, template_grid)
            setattr(owner, shape_key, (ny, nx))
            print(
                f"[{owner.__name__}] stream={stream_name} template loaded: "
                f"grid=({ny}x{nx})  n_output_points={ny * nx}"
            )
            return template_grid, (ny, nx)
        except Exception as _e:
            msg = f"failed to load template '{template_path}': {_e}"

    _key = f"_{tag}_template_error_reported_{stream_name}"
    if not getattr(owner, _key, False):
        setattr(owner, _key, True)
        print(f"[{owner.__name__}] stream={stream_name} {msg}. Setting loss to zero.")
    return None, None


def _haar_energy_term(t_b, p_b, m, field_var, eps_rel, eps_field_rel, eps_abs,
                      ensemble_mode, window, min_valid_frac, stride=0, shift=(0, 0)):
    """
    Squared log energy ratio for one Haar level, averaged over the 3 bands.

    t_b : (C,3,h,w) target detail coefficients (detached)
    p_b : (E,C,3,h,w) predicted detail coefficients
    m   : (C,1,h,w) validity mask (float)
    window : 0 -> one domain-mean energy per (channel, band) (original behaviour);
             w > 1 -> energies in non-overlapping w x w coefficient windows, one log ratio
             per window, averaged over windows weighted by their number of valid
             coefficients. Windows with < min_valid_frac * w^2 valid coefficients are skipped.
    stride : step between windows in coefficients (0 -> = window, non-overlapping);
             stride < window gives overlapping windows (no fixed window boundaries).
    shift  : (dy, dx) offset of the window grid in coefficients (random shift in training).
    Returns term (C,3) and has (C,) [channel has at least one usable window].
    """
    if window <= 1:
        n = m.sum((-2, -1)).squeeze(1)                                     # (C,)
        n_safe = n.clamp(min=1)[:, None]
        E_t = (t_b**2 * m).sum((-2, -1)) / n_safe                          # (C,3)
        E_p = (p_b**2 * m).sum((-2, -1)) / n_safe                          # (E,C,3)
        eps = torch.maximum(eps_rel * E_t, (eps_field_rel * field_var)[:, None]).clamp(min=eps_abs)
        log_t = torch.log(E_t + eps)
        if ensemble_mode == "per_member":
            term = ((torch.log(E_p + eps) - log_t) ** 2).mean(0)
        else:
            term = (torch.log(E_p.mean(0) + eps) - log_t) ** 2
        return term, n > 0

    C, _, h, w = t_b.shape
    E = p_b.shape[0]
    stride = window if stride <= 0 else min(stride, window)
    sy, sx = shift
    # pad: shift offset at top/left (invalid cells), then enough at bottom/right so that
    # the windows tile the padded grid exactly: (size - window) % stride == 0
    hh, ww = h + sy, w + sx
    ph = (window - hh) if hh < window else (-(hh - window)) % stride
    pw = (window - ww) if ww < window else (-(ww - window)) % stride
    if sy or sx or ph or pw:
        pad4 = (sx, pw, sy, ph)
        t_b = F.pad(t_b, pad4)
        p_b = F.pad(p_b, pad4)
        m = F.pad(m, pad4)
    hp, wp = t_b.shape[-2:]
    k = window * window

    def wsum(x):  # sum over (possibly overlapping) windows; (..., hp, wp) -> (..., H, W)
        lead = x.shape[:-2]
        y = F.avg_pool2d(x.reshape(-1, 1, hp, wp), window, stride=stride) * k
        return y.reshape(*lead, y.shape[-2], y.shape[-1])

    N = wsum(m)                                                            # (C,1,H,W)
    S_t = wsum(t_b**2 * m)                                                 # (C,3,H,W)
    S_p = wsum(p_b**2 * m.unsqueeze(0))                                    # (E,C,3,H,W)
    wv = (N >= min_valid_frac * k).float()                                 # (C,1,H,W)
    N_safe = N.clamp(min=1)
    E_t = S_t / N_safe
    E_p = S_p / N_safe
    eps = torch.maximum(eps_rel * E_t, (eps_field_rel * field_var)[:, None, None, None])
    eps = eps.clamp(min=eps_abs)
    log_t = torch.log(E_t + eps)
    if ensemble_mode == "per_member":
        term_w = ((torch.log(E_p + eps) - log_t) ** 2).mean(0)             # (C,3,H,W)
    else:
        term_w = (torch.log(E_p.mean(0) + eps) - log_t) ** 2
    wt = N * wv                                                            # (C,1,H,W)
    den = wt.sum((-2, -1))                                                 # (C,1)
    term = (term_w * wt).sum((-2, -1)) / den.clamp(min=1)                  # (C,3)
    return term, den.squeeze(1) > 0


def global_haar_energy_reshape(
    target: torch.Tensor,
    pred: torch.Tensor,
    target_coords_raw: torch.Tensor,
    weights_channels: torch.Tensor | None,
    weights_points: torch.Tensor | None,
    template_path: str = "",
    num_levels: int = 3,
    level_start: int = 0,
    eps_rel: float = 0.01,
    eps_field_rel: float = 1e-4,
    eps_abs: float = 1e-8,
    min_field_var: float = 1e-8,
    ensemble_mode: str = "per_member",
    regrid_method: str = "nearest",
    monitor_every_n: int = 0,
    stream_name: str = "",
    energy_window: int = 0,
    energy_window_min_valid: float = 0.5,
    energy_window_stride: int = 0,
    energy_window_random_shift: bool = False,
    haar_random_shift: bool = False,
):
    """
    Haar detail-energy matching loss. Meant as an ADDITIONAL term next to an
    MSE-type loss (e.g. global_haar_wavelet_reshape_varweighted), weighted by
    its own config weight (lambda). On its own it does not constrain where
    structures are, only how much energy each scale/orientation carries.

    Motivation: MSE-trained models damp the energy of poorly predictable
    scales (MSE-optimal amplitude is rho * sigma_t), so a scatter of predicted
    vs target detail energy has slope < 1, worse at fine scales. This term
    pulls that slope back to 1.

    Definition. Regrid target and prediction onto the template grid, apply a
    num_levels Haar cascade, and for every level l, channel c, band
    b in {LH, HL, HH} compute the domain-mean energy over in-domain cells:

        E_t(l,c,b) = mean_cells t_b^2        E_p(l,c,b) = mean_cells p_b^2

    (the 2^l normalisation used for plotting cancels in the ratio, so it is
    omitted). The per-term loss is the squared log ratio

        ( log(E_p + eps) - log(E_t + eps) )^2

    with a within-sample, detached floor

        eps(l,c,b) = max( eps_rel * E_t(l,c,b),
                          eps_field_rel * field_var(c),
                          eps_abs )

    where field_var(c) is the in-domain variance of the target field of
    channel c in this sample. For normal samples the first term dominates and
    the loss depends only on E_p / E_t; the second term keeps a nearly empty
    band (calm sample, field still has variance) from producing huge
    penalties for a small amount of predicted texture; eps_abs is a numerical
    backstop. Channels whose field_var <= min_field_var in this sample (a
    completely flat field) contribute zero.

    Per channel the terms are averaged over the 3 bands and over the levels
    lvl >= level_start; channels are combined as in the other losses.

    Ensembles (pred has ens_size > 1). The ensemble mean is never used, since
    averaging members removes fine-scale energy by construction:
        "per_member"  : log-ratio loss per member, then averaged (default;
                        every member must have realistic energy)
        "mean_energy" : member energies averaged first, then compared
                        (constrains the ensemble only on average)
    With ens_size == 1 both are identical.

    Local energy (energy_window > 0). By default the energies are domain means, so the
    term constrains only HOW MUCH detail each scale carries, not WHERE: the model can meet
    it with texture or spikes in places where the target has none. With energy_window = W
    (in template cells at full resolution) the energies are computed in non-overlapping
    windows of about W x W template cells (W / 2^(l+1) coefficients at level l, at least 2)
    and the log ratio is taken per window, then averaged over windows (weighted by their
    number of valid coefficients). Detail must then appear where the target has detail;
    texture in calm windows is penalised. Windows with fewer than
    energy_window_min_valid x (window size) valid coefficients are skipped. The monitored
    ratios (log10ratio_L*) stay domain-wide, so they are comparable with energy_window = 0.
    Fixed, non-overlapping windows can imprint the window grid on the prediction (seams /
    blocks of window size). energy_window_stride = S (template cells; 0 = W) makes the
    windows overlap (S = W/2: every point lies in 4 windows); energy_window_random_shift =
    True shifts the window grid by a random offset at every call while gradients are
    enabled (training), so remaining window edges move and average out; validation
    (no grad) always uses the unshifted grid and stays reproducible.

    Masking. Template cells with no nearby data point (regional crop),
    padding cells, and cells where the target is NaN are excluded. A detail
    coefficient at a coarser level is used only if all four cells it is built
    from are valid.

    Monitoring. After each call the per-level ratios E_p / E_t (member-mean
    energy, detached, NaN where undefined or level skipped) are stored as
        global_haar_energy_reshape.last_energy_ratios[stream_name]
    with shape (num_levels, num_channels, 3), band order (LH, HL, HH).
    If monitor_every_n > 0, a short summary is printed every n-th call per
    stream (median over channels per level and band).

    Args:
        target            : (num_points, num_channels)
        pred              : (ens_size, num_points, num_channels)
        target_coords_raw : (num_points, 2) geographic (lat, lon) degrees
        weights_channels  : (num_channels,) or None
        weights_points    : unused, kept for API consistency
        template_path     : .npz or NetCDF template with 2D lat/lon
        num_levels        : number of Haar levels
        level_start       : first level that contributes to the loss
        eps_rel           : floor relative to the target band energy
        eps_field_rel     : floor relative to the target field variance;
                            should be well below the typical E_t/field_var
                            ratio at the finest level used (read it off the
                            energy scatter plots; ~1-10% of that ratio)
        eps_abs           : absolute numerical backstop for the floor
        min_field_var     : channels flatter than this are skipped
        ensemble_mode     : "per_member" or "mean_energy"
        regrid_method     : "nearest" or "linear" (see _reshape_regrid_to_grid)
        monitor_every_n   : print a ratio summary every n calls (0 = never)
        stream_name       : used for prints and the monitoring dict

    Returns:
        loss     : scalar
        loss_chs : (num_channels,) per-channel loss (not channel-weighted)
    """
    _self = global_haar_energy_reshape
    assert ensemble_mode in ("per_member", "mean_energy"), ensemble_mode

    if pred.dim() == 2:
        pred = pred.unsqueeze(0)
    num_points, num_channels = target.shape
    ens_size = pred.shape[0]
    dev = target.device
    C, E = num_channels, ens_size

    # NaN in target -> 0 in both, and remembered as an invalid-cell indicator
    nan_t = torch.isnan(target)
    tgt = torch.where(nan_t, torch.zeros_like(target), target).float()
    prd = torch.where(nan_t.unsqueeze(0), torch.zeros_like(pred), pred).float()

    def _zero():
        # zero loss that stays attached to the graph (safe for DDP / backward)
        z = prd.sum() * 0.0
        return z, torch.zeros(C, device=dev)

    template_grid, ny_nx = _load_haar_template(_self, template_path, stream_name, "en")
    if template_grid is None:
        return _zero()
    ny, nx = ny_nx

    # --- regrid target and every member in one call ---
    # columns ordered (member, channel); target is tiled to the same layout so
    # the helper's out-of-domain handling (p := t) lines up column by column.
    # The NaN indicator is appended to both so it is regridded identically.
    nan_ind = nan_t.float()
    p_cols = prd.permute(1, 0, 2).reshape(num_points, E * C)
    t_cols = tgt.repeat(1, E)
    t_flat, p_flat, valid_cell, empty = _reshape_regrid_to_grid(
        torch.cat([t_cols, nan_ind], dim=1),
        torch.cat([p_cols, nan_ind], dim=1),
        target_coords_raw, template_grid, ny, nx, E * C + C, dev,
        regrid_method=regrid_method, stream_name=stream_name, _report_owner=_self,
    )
    if empty:
        _key = f"_en_empty_domain_reported_{stream_name}"
        if not getattr(_self, _key, False):
            setattr(_self, _key, True)
            print(
                f"[global_haar_energy_reshape] stream={stream_name} no template "
                f"cell near any data point; check template_path vs domain. Loss=0."
            )
        return _zero()

    t_g = t_flat[:, :C].reshape(ny, nx, C).permute(2, 0, 1)                # (C,ny,nx)
    p_g = p_flat[:, : E * C].reshape(ny, nx, E, C).permute(2, 3, 0, 1)     # (E,C,ny,nx)
    nan_g = t_flat[:, E * C :].reshape(ny, nx, C).permute(2, 0, 1) > 0     # (C,ny,nx)
    valid = valid_cell.view(1, ny, nx) & ~nan_g                            # (C,ny,nx)

    # --- offset of the Haar lattice (training, optional; see _haar_grid_offset) and
    #     pad to a multiple of 2^num_levels (padding is invalid) ---
    factor = 2**num_levels
    sy, sx = _haar_grid_offset(factor, haar_random_shift, _self, stream_name)
    ny_p = int(math.ceil((ny + sy) / factor)) * factor
    nx_p = int(math.ceil((nx + sx) / factor)) * factor
    pad = (sx, nx_p - nx - sx, sy, ny_p - ny - sy)
    if any(pad):
        t_g = F.pad(t_g, pad)
        p_g = F.pad(p_g, pad)
        valid = F.pad(valid.float(), pad) > 0.5

    # --- in-domain target field variance per channel (eps reference) ---
    vf = valid.float()
    n_cells = vf.sum((-2, -1))                                             # (C,)
    t_det = t_g.detach()
    mean_c = (t_det * vf).sum((-2, -1)) / n_cells.clamp(min=1)
    field_var = (((t_det - mean_c[:, None, None]) ** 2) * vf).sum((-2, -1)) / n_cells.clamp(
        min=1
    )
    chan_active = (field_var > min_field_var) & (n_cells >= 4)             # (C,)

    # --- Haar cascade and energy loss ---
    loss_acc = torch.zeros(C, device=dev)
    n_used = torch.zeros(C, device=dev)
    ratios = torch.full((num_levels, C, 3), float("nan"), device=dev)

    t_f, p_f, v_f = t_g, p_g, valid
    for lvl in range(num_levels):
        t_LL, t_LH, t_HL, t_HH = haar_2d(t_f)      # (C,h,w)
        p_LL, p_LH, p_HL, p_HH = haar_2d(p_f)      # (E,C,h,w)
        # a coefficient is valid only if all four parent cells are valid
        v_c = v_f[..., 0::2, 0::2] & v_f[..., 1::2, 0::2] & v_f[..., 0::2, 1::2] & v_f[..., 1::2, 1::2]

        if lvl >= level_start:
            m = v_c.float().unsqueeze(1)                                   # (C,1,h,w)
            n = m.sum((-2, -1)).squeeze(1)                                 # (C,)
            n_safe = n.clamp(min=1)[:, None]                               # (C,1)

            t_b = torch.stack([t_LH, t_HL, t_HH], dim=1).detach()          # (C,3,h,w)
            p_b = torch.stack([p_LH, p_HL, p_HH], dim=2)                   # (E,C,3,h,w)

            # window size in coefficients at this level (0 = domain-wide, original)
            win = max(2, energy_window // 2 ** (lvl + 1)) if energy_window > 0 else 0
            stv, shift = 0, (0, 0)
            if win > 0:
                if energy_window_stride > 0:
                    stv = max(1, min(win, energy_window_stride // 2 ** (lvl + 1)))
                step = stv if stv > 0 else win
                if energy_window_random_shift and torch.is_grad_enabled():
                    shift = tuple(int(v) for v in torch.randint(0, step, (2,)))
            term, has = _haar_energy_term(
                t_b, p_b, m, field_var, eps_rel, eps_field_rel, eps_abs,
                ensemble_mode, win, energy_window_min_valid, stride=stv, shift=shift,
            )                                                              # (C,3), (C,)

            use = has & chan_active
            loss_acc = loss_acc + torch.where(use, term.mean(1), torch.zeros_like(n))
            n_used = n_used + use.float()

            with torch.no_grad():
                # monitoring stays domain-wide (comparable with energy_window = 0)
                E_t = (t_b**2 * m).sum((-2, -1)) / n_safe                  # (C,3)
                E_p = (p_b**2 * m).sum((-2, -1)) / n_safe                  # (E,C,3)
                r = E_p.mean(0) / E_t.clamp(min=eps_abs)
                ratios[lvl] = torch.where(use[:, None], r, torch.full_like(r, float("nan")))

        t_f, p_f, v_f = t_LL, p_LL, v_c

    loss_chs = loss_acc / n_used.clamp(min=1)
    if weights_channels is not None:
        loss = torch.mean(loss_chs * weights_channels.to(dev))
    else:
        loss = torch.mean(loss_chs)
    loss = loss + prd.sum() * 0.0  # keep attached even if every term was skipped

    # --- monitoring ---
    if not hasattr(_self, "last_energy_ratios"):
        _self.last_energy_ratios = {}
    _self.last_energy_ratios[stream_name] = ratios.detach()

    if monitor_every_n > 0:
        _ck = f"_en_call_count_{stream_name}"
        _cnt = getattr(_self, _ck, 0)
        setattr(_self, _ck, _cnt + 1)
        if _cnt % monitor_every_n == 0:
            r_np = ratios.cpu().numpy()
            parts = []
            for lvl in range(level_start, num_levels):
                with np.errstate(all="ignore"):
                    med = np.nanmedian(r_np[lvl], axis=0) if np.isfinite(r_np[lvl]).any() else [np.nan] * 3
                parts.append(
                    f"L{lvl}(LH={med[0]:.3f} HL={med[1]:.3f} HH={med[2]:.3f})"
                )
            print(
                f"[haar_energy] stream={stream_name} call={_cnt} "
                f"loss={loss.item():.4f} median Ep/Et: " + " ".join(parts)
            )

    return loss, loss_chs


# ---------------------------------------------------------------------------------------
# Healpix cell-pattern penalty
# ---------------------------------------------------------------------------------------
_CELLPAT_CACHE: dict = {}


def _cellpat_geometry(target_coords_raw, healpix_level: int, nbins: int, stream_name: str):
    """Cell index, in-cell offsets and in-cell position bin of every target point (cached)."""
    from astropy_healpix import healpy as _hpy

    lat = target_coords_raw[:, 0].detach().cpu().numpy().astype(np.float64)
    lon = target_coords_raw[:, 1].detach().cpu().numpy().astype(np.float64)
    key = (stream_name, healpix_level, nbins, lat.shape[0], float(lat.sum()), float(lon.sum()))
    g = _CELLPAT_CACHE.get(key)
    if g is None:
        nside = 2**healpix_level
        # same convention as the tokenizer (coords_to_hpyidxs): theta = colatitude, phi = lon + 180
        theta = np.deg2rad(90.0 - lat)
        phi = np.deg2rad(lon + 180.0)
        ipix = _hpy.ang2pix(nside, theta, phi, nest=True)
        th_c, ph_c = _hpy.pix2ang(nside, ipix, nest=True)
        dy = -(theta - th_c)                                               # northward offset
        dx = (np.mod(phi - ph_c + np.pi, 2 * np.pi) - np.pi) * np.sin(theta)  # eastward offset
        ucell, inv = np.unique(ipix, return_inverse=True)
        qs = np.linspace(0, 1, nbins + 1)[1:-1]
        bx = np.searchsorted(np.quantile(dx, qs), dx)
        by = np.searchsorted(np.quantile(dy, qs), dy)
        g = {
            "cell": torch.from_numpy(inv.astype(np.int64)),
            "ncell": int(inv.max()) + 1,
            "dx": torch.from_numpy((dx / (np.abs(dx).max() + 1e-30)).astype(np.float32)),
            "dy": torch.from_numpy((dy / (np.abs(dy).max() + 1e-30)).astype(np.float32)),
            "bin": torch.from_numpy((by * nbins + bx).astype(np.int64)),
            "ucell": ucell.astype(np.int64),      # nested healpix index of each (compact) cell
            "regions": {},                        # region_level -> (region of each cell, nregion)
        }
        if len(_CELLPAT_CACHE) > 16:
            _CELLPAT_CACHE.clear()
        _CELLPAT_CACHE[key] = g
    return g


def healpix_cell_pattern(
    target: torch.Tensor,
    pred: torch.Tensor,
    target_coords_raw: torch.Tensor,
    weights_channels: torch.Tensor | None,
    weights_points: torch.Tensor | None,
    healpix_level: int = 8,
    nbins: int = 8,
    min_points_per_cell: float = 16.0,
    eps_rel: float = 1.0e-6,
    stream_name: str = "",
    region_level: int | None = None,
    region_min_cells: int = 8,
):
    """
    Penalty on an error pattern that repeats inside every healpix cell (grid imprint).

    The latent has one token per healpix cell and the decoder knows where a point sits
    inside its cell, so it can add a fixed function of the in-cell position to the output:
    a regular mesh at the cell spacing. Real fields have no such pattern, hence it shows up
    in the error e = pred - target as a non-zero mean over ALL cells at fixed in-cell
    position, while ordinary forecast errors (different sign in every cell) average out.

        d    = e - (mean of e over its cell) - (least-squares plane of e in its cell)
        M_b  = mean of d over all points in in-cell position bin b   (nbins x nbins bins)
        loss = sum_b (n_b / N) M_b^2 / var_ref           per channel, then channel mean

    var_ref (detached) is the variance of the TARGET inside cells after removing each
    cell's own plane, so the loss reads "repeated-pattern variance as a fraction of the
    true sub-cell variability" (~0.03-0.05 observed in forecasts, 0.000 in the autoencoder).

    region_level (None = as above, one average over the whole domain):
    the pattern is measured separately inside each healpix cell of level `region_level`
    (e.g. 5 -> groups of 64 level-8 cells). A pattern whose sign or strength changes from
    region to region (e.g. dots that follow the wind) cancels in the domain-wide average
    but not here. A pattern identical everywhere is seen by both, so the regional version
    replaces the global one. With few cells per group ordinary errors no longer average
    out, so M_b^2 is replaced by its unbiased estimate: the average product of the in-cell
    patterns of two DIFFERENT cells of the group,

        U_rb = (S_rb^2 - sum_c s_cb^2) / (n_rb^2 - sum_c n_cb^2)

    (s_cb, n_cb: sum of d and number of points of cell c in bin b; S_rb, n_rb: the same
    summed over the cells c of region r). Its expectation is 0 for errors unrelated between
    cells. The channel total is clamped at 0 so that anti-correlated cells are not rewarded.
    Regions with fewer than region_min_cells cells (domain border) are skipped.

    Streams with fewer than min_points_per_cell points per cell (e.g. ERA5 at its coarse
    level) are skipped (loss 0). target_coords_raw: (N, 2) lat, lon in degrees.
    """
    N, C = target.shape
    zero = (
        torch.tensor(0.0, device=target.device, requires_grad=True),
        torch.zeros(C, device=target.device),
    )
    if N == 0:
        return zero
    g = _cellpat_geometry(target_coords_raw, healpix_level, nbins, stream_name)
    ncell = g["ncell"]
    if N / max(ncell, 1) < min_points_per_cell:
        return zero
    dev = target.device
    cell, bidx = g["cell"].to(dev), g["bin"].to(dev)
    dx, dy = g["dx"].to(dev).unsqueeze(1), g["dy"].to(dev).unsqueeze(1)
    pred = pred.float()
    ok = torch.isfinite(target).all(dim=1) & torch.isfinite(pred).all(dim=(0, 2))
    w = ok.float().unsqueeze(1)                                            # (N, 1)
    nw = w.sum().clamp(min=1.0)
    t = torch.where(ok.unsqueeze(1), target.float(), torch.zeros_like(target, dtype=torch.float32))
    cnt = torch.zeros(ncell, 1, device=dev).index_add_(0, cell, w)

    def csum(v):
        return torch.zeros(ncell, v.shape[1], device=dev, dtype=v.dtype).index_add_(0, cell, v)

    def within(v):                                                         # v - cell mean
        return (v - (csum(v * w) / cnt.clamp(min=1.0))[cell]) * w

    with torch.no_grad():
        xc, yc = within(dx), within(dy)
        sxx, syy, sxy = csum(xc * xc), csum(yc * yc), csum(xc * yc)
        det = sxx * syy - sxy * sxy
        good = (det.abs() > 1e-20) & (cnt >= 6)                              # (ncell, 1)
        det = torch.where(good, det, torch.ones_like(det))
        gmask = good.float()

    def deplane(v):
        """v - cell mean - the cell's own least-squares plane (linear in v: differentiable).

        Without this, a large-scale error gradient (every cell tilted the same way) would
        count as a 'repeated pattern' although it has nothing to do with the cell grid.
        """
        dv = within(v)
        sxd, syd = csum(xc * dv), csum(yc * dv)
        a = (syy * sxd - sxy * syd) / det * gmask
        b = (sxx * syd - sxy * sxd) / det * gmask
        return dv - (a[cell] * xc + b[cell] * yc)

    with torch.no_grad():
        # reference: sub-cell variability of the target after removing each cell's plane
        rt = deplane(t)
        field_var = ((t - (t * w).sum(0) / nw) ** 2 * w).sum(0) / nw
        var_ref = torch.maximum((rt**2).sum(0) / nw, eps_rel * field_var).clamp(min=1e-20)
        nb = nbins * nbins
        bcnt = torch.zeros(nb, 1, device=dev).index_add_(0, bidx, w)

    regional = region_level is not None and 0 <= int(region_level) < int(healpix_level)
    if regional:
        with torch.no_grad():
            rl = int(region_level)
            if rl not in g["regions"]:
                par = g["ucell"] >> (2 * (int(healpix_level) - rl))
                _, rinv = np.unique(par, return_inverse=True)
                g["regions"][rl] = (torch.from_numpy(rinv.astype(np.int64)), int(rinv.max()) + 1)
            reg_of_cell, nreg = g["regions"][rl]
            reg_of_cell = reg_of_cell.to(dev)
            cb = cell * nb + bidx                                            # (N,) cell-bin index
            rb_of_cb = (reg_of_cell.unsqueeze(1) * nb
                        + torch.arange(nb, device=dev).unsqueeze(0)).reshape(-1)
            n_cb = torch.zeros(ncell * nb, 1, device=dev).index_add_(0, cb, w)
            n_rb = torch.zeros(nreg * nb, 1, device=dev).index_add_(0, rb_of_cb, n_cb)
            n2_rb = torch.zeros(nreg * nb, 1, device=dev).index_add_(0, rb_of_cb, n_cb**2)
            cells_in_reg = torch.zeros(nreg, 1, device=dev).index_add_(
                0, reg_of_cell, (cnt > 0).float()
            )
            pairs = n_rb**2 - n2_rb                                          # ordered point pairs
            use = (pairs > 0.5) & (
                cells_in_reg.repeat_interleave(nb, dim=0) >= float(region_min_cells)
            )
            wgt = n_rb * use.float()
            wgt = wgt / wgt.sum().clamp(min=1.0)
            pairs = torch.where(use, pairs, torch.ones_like(pairs))

    loss_chs = torch.zeros(C, device=dev)
    for ie in range(pred.shape[0]):
        e = torch.where(ok.unsqueeze(1), pred[ie] - t, torch.zeros_like(t))
        d = deplane(e)
        if regional:
            s_cb = torch.zeros(ncell * nb, C, device=dev, dtype=d.dtype).index_add_(0, cb, d)
            S_rb = torch.zeros(nreg * nb, C, device=dev, dtype=d.dtype).index_add_(0, rb_of_cb, s_cb)
            Q_rb = torch.zeros(nreg * nb, C, device=dev, dtype=d.dtype).index_add_(
                0, rb_of_cb, s_cb**2
            )
            U = (S_rb**2 - Q_rb) / pairs
            loss_chs = loss_chs + torch.relu((U * wgt).sum(0)) / var_ref
        else:
            M = torch.zeros(nb, C, device=dev, dtype=d.dtype).index_add_(0, bidx, d) / bcnt.clamp(min=1.0)
            loss_chs = loss_chs + (M**2 * bcnt).sum(0) / nw / var_ref
    loss_chs = loss_chs / pred.shape[0]

    if weights_channels is not None:
        wc = weights_channels.to(dev).float()
        loss = (loss_chs * wc).sum() / wc.sum().clamp(min=1e-12)
    else:
        loss = loss_chs.mean()
    return loss, loss_chs.detach()
