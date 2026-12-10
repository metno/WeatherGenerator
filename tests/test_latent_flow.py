# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

"""Tests of the probabilistic latent downscaler (model/latent_flow.py) and its wiring."""

import copy
import logging
import socket
import sys
import types
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

try:  # pragma: no cover
    import flash_attn  # noqa: F401
except ImportError:  # pragma: no cover
    _fa = types.ModuleType("flash_attn")

    def _flash_attn_func(q, k, v, softcap=0.0, dropout_p=0.0, **kwargs):
        o = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float()
        )
        return o.transpose(1, 2).to(q.dtype)

    _fa.flash_attn_func = _flash_attn_func
    _fa.flash_attn_varlen_func = None
    sys.modules["flash_attn"] = _fa

from weathergen.datasets.masking import Masker  # noqa: E402
from weathergen.model.init_utils import reinit_parameters  # noqa: E402
from weathergen.model.latent_flow import (  # noqa: E402
    STATS_FILENAME,
    LatentFlowMatcher,
    check_loaded,
    check_trainable,
    fair_crps,
    flow_provenance,
    latent_flow_cfg,
    latent_flow_target,
    stats_candidates,
)
from weathergen.model.model import Model, ModelOutput  # noqa: E402
from weathergen.model.model_interface import apply_freezing, set_frozen_eval  # noqa: E402
from weathergen.model.utils import apply_fct_to_blocks  # noqa: E402
from weathergen.train.loss_modules.loss_functions import kernel_crps  # noqa: E402
from weathergen.train.loss_modules.loss_module_latent_flow import LossLatentFlow  # noqa: E402
from weathergen.train.loss_modules.loss_module_ssl import _masked_l1_per_sample  # noqa: E402

B, N, D, DH = 2, 12, 8, 6
CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def _cfg(**over):
    base = {
        "enabled": True,
        "net": {
            "dim": 16,
            "num_blocks": 2,
            "num_heads": 2,
            "mlp_hidden_factor": 2,
            "cross_attention": False,
            "checkpoint": False,
        },
        "sampler": {"num_steps": 4, "num_members": 3, "member_chunk": 2},
    }
    for k, v in over.items():
        base[k] = {**base[k], **v} if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return latent_flow_cfg(OmegaConf.create({"latent_flow": base}))


def _xyz(n=N):
    rng = np.random.default_rng(0)
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _set_stats(flow, mean=0.0, std=1.0, mask=None, cond=None):
    d = flow.dim_latent
    flow._apply_stats(
        {
            "mean": np.full(d, mean, np.float32),
            "std": np.full(d, std, np.float32),
            "cell_mask": mask,
            "cond": cond,
        },
        {"source": "test"},
    )
    return flow


def _flow(stats=True, **over):
    torch.manual_seed(0)
    flow = LatentFlowMatcher(_cfg(**over), 8, D, DH, _xyz())
    return _set_stats(flow) if stats else flow


def _randomise(module):
    with torch.no_grad():
        for p in module.parameters():
            p.add_(0.05 * torch.randn_like(p))


def _terms(flow, valid=None):
    valid = torch.ones(B, N, dtype=torch.bool) if valid is None else valid
    return flow.training_terms(
        torch.randn(B, N, D), torch.randn(B, N, D), torch.randn(B, N, DH), valid
    )


# ------------------------------------------------------------------ flow maths -------


def test_cfg_disabled_and_defaults():
    assert latent_flow_cfg(OmegaConf.create({})) is None
    assert latent_flow_cfg(OmegaConf.create({"latent_flow": {"enabled": False}})) is None
    cfg = latent_flow_cfg(OmegaConf.create({"latent_flow": {"enabled": True}}))
    assert cfg["net"]["cross_attention"] and cfg["net"]["num_blocks"] == 3
    assert cfg["stats"]["dataset"] == "calibration" and cfg["cond_norm"] == "standardize"


def test_zero_init_untrained_model_is_gaussian_baseline():
    flow = _flow()
    y_hat, h = torch.randn(B, N, D), torch.randn(B, N, DH)
    v = flow.velocity(torch.randn(B, N, D), torch.rand(B), flow.net.conditioning(y_hat, h))
    assert torch.count_nonzero(v) == 0
    torch.manual_seed(1)
    r = flow.sample(y_hat, h, num_members=3)
    torch.manual_seed(1)
    eps = torch.randn(B * 2, N, D)  # first chunk of 2 members
    assert torch.allclose(r[:, :2].reshape(B * 2, N, D), eps)
    _set_stats(flow, 0.5, 2.0)
    assert torch.allclose(flow.to_latent(y_hat, r), y_hat.unsqueeze(1) + 0.5 + 2.0 * r)


def test_reinit_keeps_zero_init():
    flow = _flow(net={"cross_attention": True})
    _randomise(flow)
    reinit_parameters(flow)
    for blk in flow.net.blocks:
        assert torch.count_nonzero(blk.ada[1].weight) == 0
    assert torch.count_nonzero(flow.net.proj_out.weight) == 0
    assert torch.count_nonzero(flow.net.in_state.weight) > 0


@pytest.mark.parametrize("spatial,cross", [(False, False), (True, True)])
def test_training_terms_and_loss_backprop(spatial, cross):
    flow = _flow(net={"spatial_adaln": spatial, "cross_attention": cross, "checkpoint": True})
    _randomise(flow)
    flow.train()
    valid = torch.ones(B, N, dtype=torch.bool)
    valid[1, :5] = False
    z = torch.randn(B, N, D)
    z[1, :5] = float("nan")  # off-domain cells must not poison the loss
    terms = flow.training_terms(z, torch.randn(B, N, D), torch.randn(B, N, DH), valid)
    out = ModelOutput(1)
    out.add_latent_prediction(0, "latent_flow", terms)
    lv = LossLatentFlow(None, None, "train", "cpu", FM={"weight": 1.0}).compute_loss(out)
    assert torch.isfinite(lv.loss) and lv.loss.item() > 0
    lv.loss.backward()
    g = flow.net.proj_out.weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0


def test_target_is_r_minus_eps():
    flow = _set_stats(_flow(condition_on_student=False), 0.1, 3.0)
    z, y_hat = torch.randn(B, N, D), torch.randn(B, N, D)
    torch.manual_seed(3)
    terms = flow.training_terms(z, y_hat, None, torch.ones(B, N, dtype=torch.bool))
    torch.manual_seed(3)
    r = (z - y_hat - 0.1) / 3.0
    assert torch.allclose(terms["v_target"], r - torch.randn_like(r), atol=1e-6)


def test_x_prediction_conversion():
    flow = _flow(prediction="x")
    r, eps = torch.randn(B, N, D), torch.randn(B, N, D)
    t = torch.tensor([0.3, 0.7])
    x_t = (1 - t.view(-1, 1, 1)) * eps + t.view(-1, 1, 1) * r
    flow.net.forward = lambda x, tt, cond=None, **k: r  # oracle clean residual
    assert torch.allclose(flow.velocity(x_t, t, None), r - eps, atol=1e-5)


def test_sampler_with_constant_velocity():
    flow = _flow()
    flow.velocity = lambda x, t, cond: torch.full_like(x, 2.0)
    torch.manual_seed(5)
    r = flow.sample(torch.zeros(B, N, D), torch.zeros(B, N, DH), num_members=3, num_steps=5)
    torch.manual_seed(5)
    eps0 = torch.randn(B * 2, N, D).view(B, 2, N, D)
    assert r.shape == (B, 3, N, D) and torch.allclose(r[:, :2], eps0 + 2.0, atol=1e-5)


def test_fair_crps_matches_kernel_crps():
    torch.manual_seed(0)
    members, truth = torch.randn(1, 5, N, D), torch.randn(1, N, D)
    ref, _ = kernel_crps(truth[0], members[0], None, None, fair=True)
    assert torch.allclose(fair_crps(members, truth, torch.ones(1, N).bool()), ref, atol=1e-5)


def test_latent_flow_target_reorders_to_students():
    z = torch.arange(3.0).view(3, 1, 1).expand(3, N, D)
    tgt = types.SimpleNamespace(
        latent={"JEPA": {8: z}, "JEPA_valid": {-1: torch.ones(3, N, dtype=torch.bool)}}
    )
    meta = ([[2], [0]], [None, None], None, None)  # student 0 -> teacher 2, 1 -> 0
    zz, valid = latent_flow_target({"st": tgt, "p": types.SimpleNamespace(latent={})}, meta, 8)
    assert zz[:, 0, 0].tolist() == [2.0, 0.0] and valid.shape == (2, N)
    assert latent_flow_target({"p": types.SimpleNamespace(latent={})}, meta, 8) is None


# ------------------------------------------------------------------ statistics -------


def _acc(flow, rng, k=3, h=True):
    zs, ys = [], []
    for _ in range(k):
        z = torch.as_tensor(rng.normal(2.0, 3.0, (B, N, D)), dtype=torch.float32)
        y = z - torch.as_tensor(rng.normal(0.5, 0.7, (B, N, D)), dtype=torch.float32)
        v = torch.as_tensor(rng.random((B, N)) > 0.2)
        flow.accumulate_stats(z, y, v, torch.randn(B, N, DH) if h else None)
        zs.append(z[v].numpy()), ys.append(y[v].numpy())
    return np.concatenate(zs), np.concatenate(ys)


def test_stats_match_numpy_r2_and_explained_variance():
    flow = _flow(stats=False)
    z, y = _acc(flow, np.random.default_rng(1))
    summary = flow.finalize_stats({"ae_run": "AE"})
    r = z - y
    assert np.allclose(flow.res_mean.numpy(), r.mean(0), atol=1e-5)
    assert np.allclose(flow.res_std.numpy(), r.std(0), atol=1e-5)
    ev = 1 - r.var(0) / z.var(0)
    r2 = 1 - (r**2).mean(0) / z.var(0)  # bias (mean 0.5) penalised
    assert np.allclose(flow.stats_info["explained_variance"], ev, atol=1e-5)
    assert np.allclose(flow.stats_info["r2"], r2, atol=1e-5)
    assert (flow.stats_info["r2"] < flow.stats_info["explained_variance"]).all()
    assert abs(summary["r2_median"] - float(torch.tensor(r2).median())) < 1e-5
    assert not flow.needs_stats


def test_finalize_without_samples_on_this_rank():
    flow = _flow(stats=False)
    with pytest.raises(RuntimeError):  # single process: nothing anywhere -> clear error
        flow.finalize_stats()
    buf = flow.res_mean
    _acc(flow, np.random.default_rng(0), k=1)
    flow.finalize_stats()
    assert flow.res_mean is buf  # updated in place (DDP buffer references stay valid)


def test_cell_mask_from_data_fraction():
    flow = _flow(stats=False)
    valid = torch.ones(B, N, dtype=torch.bool)
    valid[:, :3] = False  # cells 0..2 never have data
    flow.accumulate_stats(torch.randn(B, N, D), torch.randn(B, N, D), valid, torch.randn(B, N, DH))
    flow.finalize_stats()
    assert flow.cell_mask[:3].tolist() == [False] * 3 and flow.cell_mask[3:].all()
    flow.train()
    terms = _terms(flow)
    assert not terms["mask"][:, :3].any()  # never in the loss
    r = flow.sample(torch.randn(B, N, D), torch.randn(B, N, DH))
    assert (r[:, :, :3] == 0).all() and (r[:, :, 3:] != 0).any()  # R = 0 at masked cells


def test_masked_cells_do_not_influence_the_others():
    flow = _flow()
    _randomise(flow)
    mask = np.ones(N, bool)
    mask[:3] = False
    _set_stats(flow, mask=mask)
    flow.eval()
    x, y, h = torch.randn(B, N, D), torch.randn(B, N, D), torch.randn(B, N, DH)
    t = torch.full((B,), 0.4)
    v1 = flow.velocity(x, t, flow.net.conditioning(y, h))
    x2, y2 = x.clone(), y.clone()
    x2[:, :3] += 10.0
    y2[:, :3] -= 7.0
    v2 = flow.velocity(x2, t, flow.net.conditioning(y2, h))
    assert torch.allclose(v1[:, 3:], v2[:, 3:], atol=1e-5)


def test_stats_save_load_roundtrip_and_meta_device(tmp_path):
    flow = _flow(stats=False)
    _acc(flow, np.random.default_rng(2))
    flow.finalize_stats({"ae_run": "AE", "jepa_run": "JEPA", "dataset": "calibration"})
    path = tmp_path / STATS_FILENAME
    flow.save_stats(path)
    # FSDP-like: constructed on the meta device, statistics set, buffers rebuilt
    with torch.device("meta"):
        flow2 = LatentFlowMatcher(_cfg(), 8, D, DH, _xyz())
    flow2.load_stats(path, expect={"ae_run": "AE", "jepa_run": "JEPA"})
    flow2.rebuild_buffers(torch.device("cpu"))
    for name in ("res_mean", "res_std", "cell_mask"):
        assert torch.equal(getattr(flow2, name), getattr(flow, name)), name
    for name in ("pred_mean", "pred_std", "student_mean", "student_std"):
        assert torch.allclose(getattr(flow2.net, name), getattr(flow.net, name)), name
    assert flow2.stats_info["ae_run"] == "AE" and flow2.net.cond_stats_ready
    # EMA copy
    flow3 = _flow(stats=False)
    flow3.copy_stats_from(flow2)
    assert torch.equal(flow3.res_std, flow.res_std) and not flow3.needs_stats


def test_stats_provenance_and_geometry_checks(tmp_path):
    flow = _flow(stats=False)
    _acc(flow, np.random.default_rng(3))
    flow.finalize_stats({"ae_run": "AE", "jepa_run": "JEPA"})
    path = tmp_path / STATS_FILENAME
    flow.save_stats(path)
    with pytest.raises(ValueError, match="do not belong"):
        _flow(stats=False).load_stats(path, expect={"ae_run": "AE", "jepa_run": "JEPA2"})
    other = LatentFlowMatcher(_cfg(), 8, D + 1, DH, _xyz())
    with pytest.raises(ValueError, match="do not fit"):
        other.load_stats(path)


def test_untrained_statistics_refuse_sampling():
    flow = _flow(stats=False)
    with pytest.raises(AssertionError, match="statistics"):
        flow.sample(torch.randn(B, N, D), torch.randn(B, N, DH))


def test_stats_candidates_order():
    cf = OmegaConf.create(
        {
            "general": {"run_id": "NEW"},
            "from_run_id": "OLD",
            "latent_flow": {"stats_file": "/x/s.npz", "stats_from_run": "S"},
            "init_from": [
                {"run_id": "JEPA", "include": ["encoder\\..*"]},
                {"run_id": "FLOW", "include": ["latent_flow\\..*"]},
            ],
        }
    )
    c = stats_candidates(cf, lambda rid: Path("/m") / rid)
    assert [str(p) for p, _ in c] == [
        "/x/s.npz",
        f"/m/NEW/{STATS_FILENAME}",
        f"/m/OLD/{STATS_FILENAME}",
        f"/m/S/{STATS_FILENAME}",
        f"/m/FLOW/{STATS_FILENAME}",
    ]


def test_conditioning_standardised_with_fixed_stats():
    flow = _flow(stats=False)
    y_hat, h = torch.randn(B, N, D) * 5 + 2, torch.randn(B, N, DH) * 3 - 1
    c0 = flow.net._normalise_cond(y_hat, "pred")  # before the stats: LayerNorm fallback
    assert torch.allclose(c0.mean(-1), torch.zeros(B, N), atol=1e-4)
    flow.accumulate_stats(torch.randn(B, N, D), y_hat, torch.ones(B, N).bool(), h)
    flow.finalize_stats()
    yf, hf = y_hat.reshape(-1, D), h.reshape(-1, DH)
    expect = (y_hat - yf.mean(0)) / yf.std(0, unbiased=False)
    assert torch.allclose(flow.net._normalise_cond(y_hat, "pred"), expect, atol=1e-4)
    hexp = (h - hf.mean(0)) / hf.std(0, unbiased=False)
    assert torch.allclose(flow.net._normalise_cond(h, "student"), hexp, atol=1e-4)
    a = flow.net._normalise_cond(flow.net.pred_mean + 2 * flow.net.pred_std, "pred")
    assert torch.allclose(a, torch.full_like(a, 2.0), atol=1e-5)  # magnitude kept


# ------------------------------------------------------------------ loss ------------


def test_loss_raises_without_terms_in_training_only():
    loss = LossLatentFlow(None, None, "train", "cpu", FM={"weight": 1.0})
    with pytest.raises(RuntimeError, match="FrozenTeacher"):
        loss.compute_loss(ModelOutput(1))
    val = LossLatentFlow(None, None, "val", "cpu", FM={"weight": 1.0})
    assert list(val.compute_loss(ModelOutput(1)).losses_all) == ["FM", "FM_t_lo", "FM_t_hi"]


def test_loss_without_valid_cells_is_graph_connected_zero():
    flow = _flow()
    _randomise(flow)
    out = ModelOutput(1)
    out.add_latent_prediction(0, "latent_flow", _terms(flow, torch.zeros(B, N, dtype=torch.bool)))
    lv = LossLatentFlow(None, None, "train", "cpu").compute_loss(out)
    assert lv.loss.item() == 0.0 and lv.loss.grad_fn is not None
    lv.loss.backward()  # every flow parameter takes part (zero gradient), no rank skips
    assert flow.net.proj_out.weight.grad is not None
    assert list(lv.losses_all) == ["FM", "FM_t_lo", "FM_t_hi"]  # fixed keys (DDP logging)


def test_masked_l1_default_unchanged_and_mse():
    s, t = torch.randn(B, N, D), torch.randn(B, N, D)
    m = torch.rand(B, N) > 0.3
    loss, _ = _masked_l1_per_sample(s, t, m)
    ref = ((s - t).abs().mean(-1) * m).sum(-1) / m.sum(-1)
    assert torch.equal(loss, _masked_l1_per_sample(s, t, m, metric="l1")[0])
    assert torch.allclose(loss, ref.mean())
    mse, _ = _masked_l1_per_sample(s, t, m, metric="mse")
    assert torch.allclose(mse, ((((s - t) ** 2).mean(-1) * m).sum(-1) / m.sum(-1)).mean())


# ------------------------------------------------------------------ model step -------


def _fake_model(flow, training, adapter=True, ens=1):
    """Minimal stand-in for Model with the attributes used by latent_flow_step."""
    fake = types.SimpleNamespace(
        latent_flow=flow,
        latent_adapter=object() if adapter else None,
        latent_decoder=None,
        num_aux_tokens=1,
        training=training,
        healpix_level=8,
    )
    calls = []

    def predict_decoders(model_params, step, tokens, batch, output, tokens_lvl=None):
        calls.append(tokens)
        per_sample = tuple(
            tokens[i : i + 1, 1:].mean(-1, keepdim=True).expand(ens, -1, -1) for i in range(B)
        )
        output.add_physical_prediction(step, "CARRA2", per_sample)
        return output

    fake.predict_decoders = predict_decoders
    fake._decode_latent_members = partial(Model._decode_latent_members, fake)
    return fake, calls


def _step(fake, flow_target, training=None, dec=True):
    tokens = torch.randn(B, 1 + N, DH)
    dec_lvl = {8: torch.randn(B, 1 + N, D)} if dec else None
    return Model.latent_flow_step(
        fake, None, 0, None, ModelOutput(1), tokens, None, dec_lvl, flow_target
    )


def test_model_step_training_terms_without_sampling():
    fake, calls = _fake_model(_flow(), training=True)
    z, valid = torch.randn(B, N, D), torch.ones(B, N, dtype=torch.bool)
    out = _step(fake, (z, valid))
    assert "latent_flow" in out.latent[0] and not calls  # no decoding in flow training


def test_ensemble_without_carra2_inputs_and_dimensions():
    flow = _flow()
    flow.eval()
    fake, calls = _fake_model(flow, training=False)
    out = _step(fake, None)  # inference: no teacher, no CARRA2
    preds = out.physical[0]["CARRA2"]
    assert len(preds) == B and preds[0].shape == (3, N, 1)  # 3 members, 1 per latent
    assert len(calls) == 3 and calls[0].shape == (B, 1 + N, D)
    assert "latent_flow" not in out.latent[0]


def test_ensemble_head_with_several_outputs_refused():
    flow = _flow()
    flow.eval()
    fake, _ = _fake_model(flow, training=False, ens=2)
    with pytest.raises(ValueError, match="ens_size"):
        _step(fake, None)


def test_validation_diagnostics_with_teacher():
    flow = _flow()
    flow.eval()
    fake, _ = _fake_model(flow, training=False)
    out = _step(fake, (torch.randn(B, N, D), torch.ones(B, N, dtype=torch.bool)))
    diag = out.latent[0]["latent_flow"]["diagnostics"]
    assert set(diag) >= {"crps_flow", "crps_gauss_baseline", "mae_deterministic"}


def test_model_step_stats_pass_only_accumulates():
    flow = _flow(stats=False)
    flow.collecting_stats = True
    fake, calls = _fake_model(flow, training=False, adapter=False)
    out = ModelOutput(1)
    out.add_latent_prediction(0, "JEPA", {8: torch.randn(B, N, D)})
    z, valid = torch.randn(B, N, D), torch.ones(B, N, dtype=torch.bool)
    out = Model.latent_flow_step(
        fake, None, 0, None, out, torch.randn(B, 1 + N, DH), None, None, (z, valid)
    )
    assert "latent_flow" not in out.latent[0] and not calls and flow._acc is not None
    assert not flow.decodes(False)  # the deterministic decoding is skipped as well


def test_decoder_finetuning_gradients_reach_the_decoder_not_the_flow():
    flow = _flow(decode={"during_training": True, "num_members_train": 2})
    _randomise(flow)
    for p in flow.parameters():
        p.requires_grad_(False)
    fake, _ = _fake_model(flow, training=True)
    dec = torch.nn.Linear(D, 1)

    def predict_decoders(model_params, step, tokens, batch, output, tokens_lvl=None):
        output.add_physical_prediction(
            step, "CARRA2", tuple(dec(tokens[i : i + 1, 1:]) for i in range(B))
        )
        return output

    fake.predict_decoders = predict_decoders
    out = _step(fake, None)
    ens = out.physical[0]["CARRA2"][0]
    assert ens.shape == (2, N, 1) and "latent_flow" not in out.latent[0]
    loss, _ = kernel_crps(torch.randn(N, 1), ens, None, None)
    loss.backward()
    assert dec.weight.grad is not None and dec.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in flow.parameters())


# ------------------------------------------------------------------ real model -------

_BBOX = {"lon_min": 0.0, "lon_max": 30.0, "lat_min": 55.0, "lat_max": 72.0}


def _stream(name, sid, lvl, target=False, extra=None):
    d = {
        "type": "anemoi",
        "name": name,
        "filenames": ["x.zarr"],
        "stream_id": sid,
        "latent_level": lvl,
        "token_size": 8,
        "frequency": "06:00:00",
        "embed": {
            "net": "transformer",
            "num_tokens": 1,
            "num_heads": 2,
            "dim_embed": 16,
            "num_blocks": 1,
        },
        "embed_target_coords": {"net": "linear", "dim_embed": 16},
        "target_readout": {"num_layers": 1, "num_heads": 2},
        "pred_head": {"ens_size": 1, "num_layers": 1},
    }
    if not target:
        d["forcing"] = True
    else:
        d["train_target_channels"] = d["val_target_channels"] = ["a", "b", "c"]
    d.update(extra or {})
    return d


def _model_cfg(flow: bool, deep: bool = False, final_identity: bool = True, physical=False):
    cf = OmegaConf.load(CONFIG_DIR / "default_config.yml")
    jepa = {
        "weight": 1.0,
        "loss_extra_args": {},
        "head": "multilevel_transformer",
        "num_blocks": 1,
        "num_heads": 2,
        "intermediate_dim": 16,
        "levels": {8: {"weight": 1.0, "out_dim": 12}},
        "target_norm": "none",
        "distance": "mse",
    }
    losses = {
        "student-teacher": {
            "type": "LossLatentSSLStudentTeacher",
            "weight": 1.0,
            "loss_fcts": {"JEPA": jepa},
        }
    }
    if physical:
        losses["physical"] = {"type": "LossPhysical", "loss_fcts": {"mse": {}}}
    over = {
        "latent_levels": [{"level": 5, "domain": _BBOX}, {"level": 8, "domain": _BBOX}],
        "ae_local_dim_embed": 16,
        "ae_local_num_heads": 2,
        "ae_adapter_num_heads": 2,
        "ae_adapter_embed": 16,
        "ae_global_dim_embed": 16,
        "ae_global_num_heads": 2,
        "ae_global_num_blocks": 2,
        "ae_aggregation_num_heads": 2,
        "fe_num_blocks": 0,
        "num_register_tokens": 2,
        "ae_local_num_queries": 1,
        "with_fsdp": False,
        "attention_dtype": "fp32",
        "latent_cascade": {"num_cycles": 1, "num_blocks": 1, "num_heads": 2, "down_rings": 1},
        "streams": {
            "ERA5": _stream("ERA5", 0, 5),
            "SEV": _stream("SEV", 1, 8),
            "CARRA2": _stream("CARRA2", 2, 8, target=True, extra={"ssl_view": "teacher"}),
        },
        "training_config": {"training_mode": ["student_teacher"], "losses": losses},
    }
    if deep:
        over["training_config"]["deep_ssl"] = {
            "enabled": True,
            "tap_after": ["global:0"],
            "final_identity": final_identity,
        }
    if flow:
        over["latent_flow"] = {
            "enabled": True,
            "net": {"dim": 16, "num_blocks": 1, "num_heads": 2, "checkpoint": False},
            "sampler": {"num_steps": 2, "num_members": 2},
        }
    return OmegaConf.merge(cf, OmegaConf.create(over))


def _build(flow: bool, **kw) -> Model:
    torch.manual_seed(0)
    return Model(_model_cfg(flow, **kw), [5, 4, 3], [0, 0, 3], [10, 10, 10]).create()


def test_real_model_bit_identical_and_flow_dims():
    plain, with_flow = _build(False), _build(True)
    assert plain.latent_flow is None
    sa, sb = plain.state_dict(), with_flow.state_dict()
    assert set(sa) <= set(sb)
    assert all(k.startswith("latent_flow.") for k in set(sb) - set(sa))
    assert all(torch.equal(sa[k], sb[k]) for k in sa)  # every other weight bit-identical
    flow = with_flow.latent_flow
    assert (flow.level, flow.dim_latent, flow.net.dim_student) == (8, 12, 16)
    assert flow.net.xyz.shape[0] == len(with_flow.domain_pyramid.domain(8))
    _randomise(flow)
    with_flow.reset_parameters()  # meta / FSDP path: zero-init layers stay zero
    assert torch.count_nonzero(flow.net.proj_out.weight) == 0
    with_flow.rebuild_ssl_buffers(torch.device("cpu"))


def test_deep_ssl_final_identity_supervises_the_consumed_latent():
    plain = _build(False, deep=True, final_identity=False)
    assert isinstance(plain.latent_heads["JEPA"].deep_proj["8"][-1], torch.nn.Linear)
    with pytest.raises(ValueError, match="final_identity"):
        _build(True, deep=True, final_identity=False)
    model = _build(True, deep=True, final_identity=True)
    head = model.latent_heads["JEPA"]
    assert isinstance(head.deep_proj["8"][-1], torch.nn.Identity)
    # predictor: the last deep target IS the prediction the decoder / flow consume
    states = {lvl: torch.randn(B, 2 + len(model.domain_pyramid.domain(lvl)), 16) for lvl in (5, 8)}
    hidden = {lvl: torch.zeros(B, s.shape[1] - 2, dtype=torch.bool) for lvl, s in states.items()}
    preds, deep = head(states, hidden)
    assert deep[8][-1] is preds[8]
    assert all(isinstance(p, torch.nn.Linear) for p in head.deep_proj["8"][:-1])


def _cf_with(model, **keys):
    cf = copy.deepcopy(model.cf)
    for k, v in keys.items():
        OmegaConf.update(cf, k, v, force_add=True)
    return cf


def _modes(model):
    base = getattr(model, "module", model)
    return {
        "model": base.training,
        "flow": all(m.training for m in base.latent_flow.modules()),
        "encoder": any(m.training for m in base.encoder.modules()),
        "predictor": any(m.training for m in base.latent_heads.modules()),
    }


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def gloo():
    if not torch.distributed.is_available():
        pytest.skip("no torch.distributed")
    torch.distributed.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{_free_port()}", rank=0, world_size=1
    )
    yield
    torch.distributed.destroy_process_group()


def test_stage3_freezing_and_eval_modes_under_ddp(gloo):
    model = _build(True)
    cf = _cf_with(model, freeze_match="path", freeze_modules=["(?!latent_flow).*", "q_cells"])
    apply_freezing(cf, model)
    ddp = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=True)
    ddp.train()
    set_frozen_eval(ddp, cf)
    assert _modes(ddp) == {"model": True, "flow": True, "encoder": False, "predictor": False}
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(n.startswith("latent_flow.") for n in trainable)
    check_trainable(ddp, cf)  # stage-3 check passes
    # legacy matching on the DDP wrapper reproduces the bug: the whole model goes to eval
    legacy = _cf_with(model, freeze_modules=["(?!latent_flow).*"])
    ddp.train()
    set_frozen_eval(ddp, legacy)
    assert _modes(ddp)["model"] is False


def test_stage3_freezing_unwrapped_model_fsdp_names():
    # FSDP2 shards in place: the module names are those of the plain model
    model = _build(True)
    cf = _cf_with(model, freeze_match="path", freeze_modules=["(?!latent_flow).*", "q_cells"])
    apply_freezing(cf, model)
    model.train()
    set_frozen_eval(model, cf)
    assert _modes(model) == {"model": True, "flow": True, "encoder": False, "predictor": False}


def test_stage4_freezing_by_registered_path():
    model = _build(True, physical=True)
    assert "CARRA2" in model.pred_heads
    names = {getattr(m, "name", None) for m in model.pred_heads.modules()}
    assert any(str(n).startswith("EnsPredictionHead") for n in names)
    path_cf = _cf_with(model, freeze_match="path", freeze_modules=["(?!pred_heads).*", "q_cells"])
    apply_freezing(path_cf, model)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(n.startswith("pred_heads.") for n in trainable)
    # legacy name matching freezes the head through its own name (the reported bug)
    model2 = _build(True, physical=True)
    apply_freezing(_cf_with(model2, freeze_modules=["(?!pred_heads).*", "q_cells"]), model2)
    assert not any(p.requires_grad for p in model2.pred_heads.parameters())


def test_check_trainable_refuses_wrong_sets():
    model = _build(True)
    cf = _cf_with(model)
    OmegaConf.update(
        cf, "training_config.losses.latent-flow", {"type": "LossLatentFlow"}, force_add=True
    )
    with pytest.raises(ValueError, match="outside latent_flow"):
        check_trainable(model, cf)  # nothing frozen
    for p in model.latent_flow.parameters():
        p.requires_grad_(False)
    with pytest.raises(ValueError, match="frozen"):
        check_trainable(model, cf)


def test_check_loaded_requires_pretrained_parts():
    model = _build(True)
    cf = _cf_with(model)
    OmegaConf.update(
        cf, "training_config.losses.latent-flow", {"type": "LossLatentFlow"}, force_add=True
    )
    model.latent_decoder = object()  # members decoded by a frozen external decoder
    all_but_flow = {
        n: "JEPA" for n, _ in model.named_parameters() if not n.startswith("latent_flow")
    }
    check_loaded(model, cf, {"loaded": all_but_flow})
    missing = dict(all_but_flow)
    missing.pop(next(n for n in missing if n.startswith("latent_heads.JEPA.")))
    with pytest.raises(ValueError, match="not loaded"):
        check_loaded(model, cf, {"loaded": missing})


def test_stage3_training_step_frozen_predictor_flow_learns():
    model = _build(True)
    cf = _cf_with(model, freeze_match="path", freeze_modules=["(?!latent_flow).*", "q_cells"])
    apply_freezing(cf, model)
    head, flow = model.latent_heads["JEPA"], model.latent_flow
    n8, n5 = (len(model.domain_pyramid.domain(lvl)) for lvl in (8, 5))
    tokens_lvl = {5: torch.randn(B, 2 + n5, 16), 8: torch.randn(B, 2 + n8, 16)}
    hidden = {
        lvl: torch.zeros(B, t.shape[1] - 2, dtype=torch.bool) for lvl, t in tokens_lvl.items()
    }
    z, valid = torch.randn(B, n8, 12), torch.ones(B, n8, dtype=torch.bool)

    def forward(training, collecting=False):
        model.train(training)
        set_frozen_eval(model, cf)
        flow.collecting_stats = collecting
        out = ModelOutput(1)
        preds, _ = head({k: v for k, v in tokens_lvl.items()}, hidden)
        out.add_latent_prediction(0, "JEPA", preds)
        return Model.latent_flow_step(
            model, None, 0, None, out, tokens_lvl[8], tokens_lvl, None, (z, valid)
        )

    with torch.no_grad():  # statistics pass
        forward(False, collecting=True)
    flow.collecting_stats = False
    flow.finalize_stats({"jepa_run": "JEPA"})
    frozen_before = {n: p.clone() for n, p in model.named_parameters() if not p.requires_grad}
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(2):
        out = forward(True)
        loss = LossLatentFlow(None, None, "train", "cpu").compute_loss(out).loss
        opt.zero_grad()
        loss.backward()
        assert all(p.grad is None for n, p in model.named_parameters() if not p.requires_grad)
        opt.step()
    assert torch.count_nonzero(flow.net.proj_out.weight) > 0  # the flow learned
    for n, p in model.named_parameters():
        if n in frozen_before:
            assert torch.equal(p, frozen_before[n]), n


# --------------------------------------------------------- configs / compatibility ----


def _merged_stage_cfg(name):
    from weathergen.common.config import _apply_replace_blocks, _load_overwrite_conf

    from weathergen.train.utils import get_active_stage_config

    base = OmegaConf.load(CONFIG_DIR / "default_config.yml")
    ov = _load_overwrite_conf(CONFIG_DIR / "latent_downscaling" / f"{name}.yml")
    c = _apply_replace_blocks(OmegaConf.merge(base, ov), ov)
    val = get_active_stage_config(
        c.training_config, c.validation_config, ["losses", "model_input", "target_input"]
    )
    return c, val


@pytest.mark.parametrize("stage", ["train", "val"])
def test_stage3_source_target_correspondence_parses(stage):
    c, val = _merged_stage_cfg("stage3_latent_flow")
    mode = c.training_config if stage == "train" else val
    tgt, src = list(mode.target_input.values()), list(mode.model_input.values())
    Masker.parse_src_target_correspondence(None, mode.losses, tgt, src)
    broken = copy.deepcopy(mode.losses)
    del broken["latent-flow"].loss_fcts.FM["target_source_correspondence"]
    with pytest.raises(AssertionError):
        Masker.parse_src_target_correspondence(None, broken, tgt, src)


def test_stage_configs_consistent():
    s2, _ = _merged_stage_cfg("stage2_jepa_alignment")
    s3, _ = _merged_stage_cfg("stage3_latent_flow")
    s4, _ = _merged_stage_cfg("stage4_decoder")
    for k in ("latent_levels", "num_register_tokens", "latent_cascade"):
        assert s2[k] == s3[k] == s4[k], k
    for c in (s2, s3, s4):
        assert c.training_config.deep_ssl.final_identity
    f3, f4 = latent_flow_cfg(s3), latent_flow_cfg(s4)
    for k in ("level", "net", "prediction", "cond_norm", "condition_on_student"):
        assert f3[k] == f4[k], k
    assert f3["net"]["cross_attention"] and s3.freeze_match == s4.freeze_match == "path"
    p3, p4 = flow_provenance(s3), flow_provenance(s4)
    assert (p3["ae_run"], p3["jepa_run"]) == ("AE_RUN", "JEPA_RUN")
    assert (p4["ae_run"], p4["jepa_run"]) == ("AE_RUN", "JEPA_RUN")  # stage 4: AE via pred_heads
    for c in (s2, s3, s4):  # identical latent pipeline (H and Z_hat) in all stages
        assert c.forecast_cascade.num_cycles == 0
        assert not c.validation_config.validate_with_ema.enabled


def test_legacy_freeze_matching_unchanged():
    model = _build(False, physical=True)
    regex = ".*encoder.*|.*latent_pre_norm.*|.*latent_heads.*"
    legacy, default = [], []

    def old_apply(model, blocks, fct):  # the function before the patch
        import re

        for name, module in model.named_modules():
            name = module.name if hasattr(module, "name") else name
            if (re.fullmatch(blocks, name) is not None) and (name != ""):
                fct(module)

    old_apply(model, regex, lambda m: legacy.append(id(m)))
    apply_fct_to_blocks(model, regex, lambda m: default.append(id(m)))
    assert legacy == default


# ------------------------------------------------------------------- flow monitor ----


def test_flow_monitor_reports(caplog):
    from weathergen.train.flow_monitor import FlowMonitor

    assert not FlowMonitor(OmegaConf.create({"train_logging": {"terminal": 10}})).enabled
    model = _build(True)
    cf = model.cf
    cf.train_logging.flow_monitor = {"every": 2}
    mon = FlowMonitor(cf)
    flow = model.latent_flow
    n, d, dh = flow.num_cells, flow.dim_latent, flow.net.dim_student
    with caplog.at_level(logging.INFO):
        mon.log_setup(model, cf.training_config)
        flow.accumulate_stats(
            torch.randn(2, n, d),
            torch.randn(2, n, d),
            torch.ones(2, n).bool(),
            torch.randn(2, n, dh),
        )
        flow.finalize_stats({"ae_run": "AE", "jepa_run": "JEPA", "dataset": "calibration"})
        mon.log_stats(flow, 2)
        for istep in range(1, 5):
            out = ModelOutput(1)
            out.add_latent_prediction(
                0,
                "latent_flow",
                flow.training_terms(
                    torch.randn(2, n, d),
                    torch.randn(2, n, d),
                    torch.randn(2, n, dh),
                    torch.ones(2, n, dtype=torch.bool),
                ),
            )
            loss = LossLatentFlow(None, None, "train", "cpu").compute_loss(out).loss
            loss.backward()
            mon.on_train_step(istep, out, model, loss)
        mon.log_losses(
            "val",
            4,
            {
                "LossLatentFlow.FM": [2.0],
                "LossLatentFlow.crps_flow": [0.5],
                "LossLatentFlow.crps_gauss_baseline": [0.6],
                "LossLatentFlow.mae_deterministic": [0.8],
                "LossLatentFlow.rmse_ens_mean": [0.7],
                "LossLatentFlow.spread": [0.3],
                "LossPhysical.CARRA2.0.kernel_crps.2t": [0.1],
            },
        )
        val = ModelOutput(1)
        val.add_physical_prediction(0, "CARRA2", (torch.randn(3, 5, 2),))
        mon.on_val_batch(0, val)
    text = caplog.text
    for piece in (
        "setup",
        "statistics estimated",
        "provenance: ae_run=AE",
        "explained variance",
        "cell mask",
        "first training batch",
        "skill",
        "per t quarter",
        "training residual R",
        "adaLN-Zero",
        "flow grad norm",
        "latent CRPS",
        "spread/skill",
        "CARRA2 kernel_crps",
        "ensemble (3, 5, 2)",
    ):
        assert piece in text, piece
    assert "monitor" not in text or "failed" not in text  # no internal failure


# ------------------------------------------------------------------- trainer wiring ---


def _fake_trainer(flow, cf):
    from weathergen.train.trainer import Trainer

    fake = types.SimpleNamespace(
        cf=cf,
        ema_model=None,
        latent_flow_module=lambda: flow,
        flow_monitor=types.SimpleNamespace(log_stats=lambda *a: None),
        _ckpt_fingerprint=lambda run, ep: f"{run}-{ep}.chkpt:1:1",
    )
    return fake, partial(Trainer.prepare_latent_flow_stats, fake)


def test_trainer_stats_resolution(tmp_path, monkeypatch):
    import weathergen.common.config as wconfig

    monkeypatch.setattr(
        wconfig, "get_path_model", lambda cf=None, run_id=None: tmp_path / (run_id or "NEW")
    )
    flow = _flow(stats=False)
    cf = OmegaConf.create(
        {
            "general": {"run_id": "NEW"},
            "world_size": 1,
            "latent_flow": {"enabled": True},
            "init_from": [{"run_id": "FLOW", "include": ["latent_flow\\..*"]}],
            "training_config": {"losses": {}},
        }
    )
    _, prepare = _fake_trainer(flow, cf)
    # a TRAINED flow (stage 4 / resume / inference) without its statistics: error, never
    # a re-estimate or mu=0, s=1
    with pytest.raises(RuntimeError, match="needs the statistics"):
        prepare(allow_estimate=True, flow_source="FLOW")
    with pytest.raises(RuntimeError, match="no statistics found"):
        prepare(allow_estimate=False)
    # the flow run's statistics (found through init_from) are used, lineage checked
    src = _flow(stats=False)
    _acc(src, np.random.default_rng(4))
    src.finalize_stats({})
    src.save_stats(tmp_path / "FLOW" / STATS_FILENAME, run_id="FLOW")
    prepare(allow_estimate=False, flow_source="FLOW")
    assert torch.equal(flow.res_std, src.res_std)
    copied = np.load(tmp_path / "NEW" / STATS_FILENAME)
    assert '"lineage": ["FLOW", "NEW"]' in str(copied["meta"])
    # statistics of another flow (lineage without the flow source): refused
    (tmp_path / "NEW" / STATS_FILENAME).unlink()
    with pytest.raises(ValueError, match="flow_source"):
        _fake_trainer(_flow(stats=False), cf)[1](allow_estimate=False, flow_source="OTHER")


def test_stats_checkpoint_provenance_mismatch(tmp_path):
    flow = _flow(stats=False)
    _acc(flow, np.random.default_rng(5))
    flow.finalize_stats({"jepa_run": "JEPA", "jepa_ckpt": "JEPA_latest.chkpt:100:1"})
    path = tmp_path / STATS_FILENAME
    flow.save_stats(path, run_id="FLOW")
    ok = _flow(stats=False)
    ok.load_stats(path, expect={"jepa_run": "JEPA", "jepa_ckpt": "JEPA_latest.chkpt:100:1"})
    with pytest.raises(ValueError, match="jepa_ckpt"):  # same run, another checkpoint file
        _flow(stats=False).load_stats(
            path, expect={"jepa_run": "JEPA", "jepa_ckpt": "JEPA_latest.chkpt:200:2"}
        )


def test_consistency_against_source_runs():
    from weathergen.model.latent_flow import check_consistency

    s2, _ = _merged_stage_cfg("stage2_jepa_alignment")
    s3, _ = _merged_stage_cfg("stage3_latent_flow")
    s4, _ = _merged_stage_cfg("stage4_decoder")
    runs = {"JEPA_RUN": s2, "FLOW_RUN": s3}
    assert len(check_consistency(s3, runs.__getitem__)) == 1
    assert len(check_consistency(s4, runs.__getitem__)) == 2
    bad = copy.deepcopy(s2)
    bad.training_config.deep_ssl.final_identity = False
    with pytest.raises(ValueError, match="final_identity"):
        check_consistency(s3, {"JEPA_RUN": bad}.__getitem__)
    bad3 = copy.deepcopy(s3)
    bad3.latent_flow.net.num_blocks = 6
    with pytest.raises(ValueError, match="latent_flow.net"):
        check_consistency(s4, {"JEPA_RUN": s2, "FLOW_RUN": bad3}.__getitem__)


# ------------------------------------------------- runtime correctness (2nd review) ---


def test_module_to_and_to_empty_do_not_collide():
    model = _build(True)
    flow = model.latent_flow
    _set_stats(flow, 0.3, 2.0)
    flow.to(torch.float64)  # nn.Module._apply must not be shadowed
    flow.to(torch.float32)
    flow.cpu()
    assert flow.res_std.dtype == torch.float32 and torch.allclose(flow.res_std, torch.tensor(2.0))
    # meta construction -> to_empty -> rebuild (FSDP / EMA path) on a real model
    with torch.device("meta"):
        meta = Model(_model_cfg(True), [5, 4, 3], [0, 0, 3], [10, 10, 10]).create()
    meta.to_empty(device="cpu")
    meta.load_state_dict(model.state_dict())
    meta.rebuild_ssl_buffers(torch.device("cpu"))
    meta.latent_flow.copy_stats_from(flow)
    assert torch.equal(meta.latent_flow.net.xyz, flow.net.xyz)
    assert torch.equal(meta.latent_flow.net.geo.freqs, flow.net.geo.freqs)
    head, mhead = model.latent_heads["JEPA"], meta.latent_heads["JEPA"]
    assert torch.equal(mhead.xyz_8, head.xyz_8)
    x, y, h = (torch.randn(1, flow.num_cells, d) for d in (12, 12, 16))
    t = torch.full((1,), 0.3)
    _randomise(flow)
    meta.load_state_dict(model.state_dict())
    v1 = flow.velocity(x, t, flow.net.conditioning(y, h))
    v2 = meta.latent_flow.velocity(x, t, meta.latent_flow.net.conditioning(y, h))
    assert torch.allclose(v1, v2, atol=1e-5)


def test_ema_rebuilds_buffers_and_copies_statistics():
    from weathergen.model.ema import EMAModel

    model = _build(True)
    _set_stats(model.latent_flow, 0.2, 1.5)
    with torch.device("meta"):
        empty = Model(_model_cfg(True), [5, 4, 3], [0, 0, 3], [10, 10, 10]).create()
    ema = EMAModel(model, empty)
    e = ema.ema_model
    assert torch.equal(e.latent_flow.net.xyz, model.latent_flow.net.xyz)
    assert torch.equal(e.latent_flow.net.geo.freqs, model.latent_flow.net.geo.freqs)
    assert torch.equal(e.latent_heads["JEPA"].xyz_8, model.latent_heads["JEPA"].xyz_8)
    assert e.latent_flow.stats_ready and torch.equal(
        e.latent_flow.res_std, model.latent_flow.res_std
    )


@pytest.mark.parametrize(
    "corrupt,match",
    [
        (lambda st: st.__setitem__("std", np.zeros(D, np.float32)), "std has values <= 0"),
        (lambda st: st["mean"].__setitem__(0, np.nan), "non-finite"),
        (lambda st: st.__setitem__("cell_mask", np.zeros(N, bool)), "no active cell"),
        (lambda st: st.__setitem__("cell_mask", np.ones(N + 1, bool)), "cell_mask has shape"),
        (lambda st: st.__setitem__("mean", np.zeros(D + 1, np.float32)), "mean has shape"),
    ],
)
def test_invalid_statistics_refused(corrupt, match):
    flow = _flow(stats=False)
    st = {
        "mean": np.zeros(D, np.float32),
        "std": np.ones(D, np.float32),
        "cell_mask": None,
        "cond": None,
    }
    corrupt(st)
    with pytest.raises(ValueError, match=match):
        flow._apply_stats(st, {})


def test_cell_geometry_mismatch_refused(tmp_path):
    ids = np.arange(N) * 3
    flow = LatentFlowMatcher(_cfg(), 8, D, DH, _xyz(), cell_ids=ids)
    _acc(flow, np.random.default_rng(6))
    flow.finalize_stats({})
    path = tmp_path / STATS_FILENAME
    flow.save_stats(path)
    LatentFlowMatcher(_cfg(), 8, D, DH, _xyz(), cell_ids=ids).load_stats(path)
    reordered = ids[::-1].copy()  # same cells, other order
    with pytest.raises(ValueError, match="cells_hash"):
        LatentFlowMatcher(_cfg(), 8, D, DH, _xyz(), cell_ids=reordered).load_stats(path)


def _ddp_worker(rank, world, port, tmpdir):
    torch.distributed.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world
    )
    torch.manual_seed(0)  # identical initialisation on every rank
    flow = LatentFlowMatcher(_cfg(), 8, D, DH, _xyz())
    # statistics pass: every rank its own data, all-reduced
    g = np.random.default_rng(100 + rank)
    for _ in range(2):
        z = torch.as_tensor(g.normal(size=(B, N, D)), dtype=torch.float32)
        flow.accumulate_stats(z, z * 0.5, torch.ones(B, N, dtype=torch.bool), torch.randn(B, N, DH))
    flow.finalize_stats({"jepa_run": "JEPA"})

    class _Step(torch.nn.Module):  # the flow runs inside the DDP forward, as in Model
        def __init__(self, flow):
            super().__init__()
            self.flow = flow

        def forward(self, z, y_hat, h, valid):
            return self.flow.training_terms(z, y_hat, h, valid)

    ddp = torch.nn.parallel.DistributedDataParallel(_Step(flow), find_unused_parameters=True)
    opt = torch.optim.AdamW([p for p in flow.parameters() if p.requires_grad], lr=1e-2)
    torch.manual_seed(10 + rank)  # different batches / noise per rank
    for _ in range(3):
        valid = torch.ones(B, N, dtype=torch.bool)
        if rank == 1:
            valid[:] = False  # a rank without valid cells must not stall the reduction
        z = torch.randn(B, N, D)
        terms = ddp(z, z * 0.5, torch.randn(B, N, DH), valid)
        out = ModelOutput(1)
        out.add_latent_prediction(0, "latent_flow", terms)
        loss = LossLatentFlow(None, None, "train", "cpu").compute_loss(out).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
    w = flow.net.proj_out.weight.detach().clone()
    ws = [torch.zeros_like(w) for _ in range(world)]
    torch.distributed.all_gather(ws, w)
    assert torch.equal(ws[0], ws[1]), "ranks diverged"
    std = [torch.zeros_like(flow.res_std) for _ in range(world)]
    torch.distributed.all_gather(std, flow.res_std)
    assert torch.equal(std[0], std[1]), "statistics differ between ranks"
    if rank == 0:
        torch.save(flow.state_dict(), Path(tmpdir) / "flow.chkpt")
        flow.save_stats(Path(tmpdir) / STATS_FILENAME, run_id="FLOW")
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


def test_distributed_training_and_checkpoint_restoration(tmp_path):
    torch.multiprocessing.spawn(
        _ddp_worker, args=(2, _free_port(), str(tmp_path)), nprocs=2, join=True
    )
    restored = LatentFlowMatcher(_cfg(), 8, D, DH, _xyz())
    restored.load_state_dict(torch.load(tmp_path / "flow.chkpt"))
    restored.load_stats(tmp_path / STATS_FILENAME, expect={"flow_source": "FLOW"})
    assert torch.count_nonzero(restored.net.proj_out.weight) > 0
    restored.eval()
    r = restored.sample(torch.randn(1, N, D), torch.randn(1, N, DH), num_members=2)
    assert torch.isfinite(r).all() and r.shape == (1, 2, N, D)
