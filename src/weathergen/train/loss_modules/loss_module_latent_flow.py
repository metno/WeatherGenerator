# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""
Flow Matching loss of the probabilistic latent downscaler (model/latent_flow.py).

The model forward builds the regression pair (velocity prediction, target R - eps) from
the frozen teacher latent; this module only reduces it:

    L_FM = mean over samples ( mean over valid cells ( mean over channels (v_pred - v)^2 ) )

Validation also logs the latent-space ensemble scores (normalised residual units):
crps_flow (flow ensemble), crps_gauss_baseline (untrained model: Z_hat + mu + s eps),
mae_deterministic (Z_hat + mu, = its CRPS), rmse_ens_mean, spread.

Config (training_config / validation_config losses):

    latent-flow:
      type: LossLatentFlow
      weight: 1.0
      loss_fcts:
        FM: {weight: 1.0}
"""

from __future__ import annotations

import logging

import torch

from weathergen.train.loss_modules.loss_module_base import LossModuleBase, LossValues

logger = logging.getLogger(__name__)


class LossLatentFlow(LossModuleBase):
    def __init__(self, cf, mode_cfg, stage, device: str, **losses):
        LossModuleBase.__init__(self)
        self.cf = cf
        self.stage = stage
        self.device = device
        self.name = "LossLatentFlow"
        fm = losses.get("FM") or {}
        self.weight_fm = float(fm.get("weight", 1.0))
        self._warned = False

    def compute_loss(self, preds, targets=None, metadata=None, **kwargs) -> LossValues:
        terms = preds.latent[0].get("latent_flow", None) if preds.latent else None
        loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        # fixed key set on every rank and step: the logger all-reduces key by key
        losses_all: dict[str, float] = {"FM": 0.0, "FM_t_lo": 0.0, "FM_t_hi": 0.0}
        if not terms or "v_pred" not in terms:
            if str(self.stage) == "train":
                # training without the regression pair would silently train nothing
                raise RuntimeError(
                    "LossLatentFlow: no Flow Matching terms in the model output (latent_flow "
                    "disabled, or no frozen-teacher latent: FrozenTeacher loss term missing?)"
                )
            if not self._warned:
                logger.warning(
                    "LossLatentFlow: no Flow Matching terms in the model output (no "
                    "frozen-teacher latent in this config): FM not computed"
                )
                self._warned = True
            return LossValues(loss=loss, losses_all=losses_all, stddev_all={})

        v_pred, v_target, mask = terms["v_pred"], terms["v_target"], terms["mask"]
        per_cell = ((v_pred.float() - v_target.float()) ** 2).mean(dim=-1)  # (B, N)
        counts = mask.sum(dim=-1)
        ok = counts > 0
        per_sample = torch.where(mask, per_cell, 0.0).sum(dim=-1) / counts.clamp(min=1)
        if not ok.any():
            # no valid cell on this rank: a zero that is still connected to the flow's
            # parameters, so that every rank takes part in the gradient reduction (FSDP/DDP)
            loss = loss + 0.0 * v_pred.sum()
        else:
            l_fm = per_sample[ok].mean()
            loss = loss + self.weight_fm * l_fm
            losses_all["FM"] = l_fm.item()
            # loss at small / large t (noise / data end of the path), diagnostics
            t = terms["t"]
            for name, sel in (("FM_t_lo", t < 0.5), ("FM_t_hi", t >= 0.5)):
                sel = sel & ok
                losses_all[name] = per_sample[sel].mean().item() if sel.any() else 0.0
        for k, v in (terms.get("diagnostics", None) or {}).items():
            losses_all[k] = float(v)
        return LossValues(loss=loss, losses_all=losses_all, stddev_all={})
