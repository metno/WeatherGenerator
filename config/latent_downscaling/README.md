# Probabilistic latent downscaler (ERA5 + SEVIRI + AVHRR -> CARRA2 ensemble)

Four runs, each an overwrite config on top of your full base config (model sizes, data
paths, stream folder). Run ids of earlier stages are referenced as `AE_RUN`, `JEPA_RUN`,
`FLOW_RUN`: replace them in the later configs.

| Stage | Config | Trains | Output |
|---|---|---|---|
| 1 | `stage1_carra2_autoencoder.yml` | CARRA2 autoencoder E_C, D_C (hl8) | `AE_RUN` |
| 2 | `stage2_jepa_alignment.yml` | student S + predictor P: Z_hat = P(S(X)) ~ E[Z \| X] (MSE, deep SSL, frozen teacher E_C) | `JEPA_RUN` |
| 3 | `stage3_latent_flow.yml` | Flow Matching head on R = (Z - Z_hat - mu) / s (everything else frozen) | `FLOW_RUN` + residual stats file |
| 4 | `stage4_decoder.yml` | CARRA2 decoder on generated latents, fair CRPS (or frozen: evaluation) | `DEC_RUN` |

```bash
train --base-config BASE.yml --config config/latent_downscaling/stage1_carra2_autoencoder.yml
train --base-config BASE.yml --config config/latent_downscaling/stage2_jepa_alignment.yml
train --base-config BASE.yml --config config/latent_downscaling/stage3_latent_flow.yml
train --base-config BASE.yml --config config/latent_downscaling/stage4_decoder.yml

# ensemble inference from ERA5 + satellites (no CARRA2 encoder, no teacher):
#   DEC_RUN = stage 4 (fine-tuned decoder, or variant A assembled without training)
inference --from-run-id DEC_RUN --config config/latent_downscaling/inference_ensemble.yml
# retrospective evaluation incl. latent scores (needs CARRA2 / the frozen teacher):
inference --from-run-id FLOW_RUN --config config/latent_downscaling/stage3_latent_flow.yml
```

## Stream roles per stage

| Stream | Stage 1 | Stages 2, 3 | Stage 4 |
|---|---|---|---|
| ERA5 | – | `latent_level: 5`, `ssl_view: student` | `latent_level: 5`, `forcing: true` |
| SEVIRI, AVHRR | – | `latent_level: 8`, `ssl_view: student` | `latent_level: 8`, `forcing: true` |
| CARRA2 | source + target, `latent_level: 8` | `latent_level: 8`, `ssl_view: teacher` (source + target channels) | `latent_level: 8`, `diagnostic: true`, `decode_levels: [8]` |

CARRA2 keeps the same name, channels and normalisation in all stages. Latent levels,
domains, `num_register_tokens`, `latent_cascade` and `deep_ssl` stay identical from stage 2
on (the flow is conditioned on the student's hl8 tokens).

## The latent flow (`latent_flow` block, model/latent_flow.py)

```
R    = (Z - Z_hat - mu) / s                        mu, s: per channel, calibration period
R_t  = (1 - t) eps + t R                           eps ~ N(0, I), t ~ logit-normal
L_FM = || v(R_t, t | Z_hat, H) - (R - eps) ||^2    masked to cells with CARRA2 data
dR/dt = v(R, t | Z_hat, H), t: 0 -> 1 (Heun, 16 steps), Z^(m) = Z_hat + mu + s R_1^(m)
```

Velocity transformer on the 5761 hl8 cells: token = W_x R_t + W_c std(Z_hat) + W_h std(H) +
geographic Fourier code; DiT blocks with adaLN-Zero (time; optionally `spatial_adaln`),
full self-attention (optionally `cross_attention` to the conditioning tokens), zero-init
output. Untrained, it samples Z_hat + mu + s eps: `crps_gauss_baseline` in the validation
log is that baseline, `mae_deterministic` the deterministic Z_hat + mu.

std(.) = per-channel standardisation with fixed statistics of the stats pass (`cond_norm:
standardize`): unlike a per-token LayerNorm it keeps the magnitude differences between cells.

Statistics (mu, s, conditioning statistics, static cell mask): looked up in order in
`latent_flow.stats_file`, this run's model directory, the continued / inference run,
`stats_from_run`, the init_from source of `latent_flow.*`; else estimated before training
on `stats.dataset`: `calibration` (default) = an independent period
`stats.calibration.{start_date, end_date}`, held-out residuals of the fitted predictor that
are not the validation / test dates (overlap is an error, so validation scores stay
unbiased); `training` = training-set residuals (too small, under-dispersive ensemble);
`validation` is rejected. The statistics are
written to `<model dir>/<run_id>/latent_flow_stats.npz` with provenance (AE / JEPA
run, dataset, samples). Loading checks the geometry and the AE / JEPA runs. A trained flow
without statistics (inference, stage 4) is an error, never a silent mu = 0, s = 1.
Cells with CARRA2 data in fewer than `stats.cell_mask_threshold` of the samples (padding)
are masked: no attention key, R = 0, also at inference (no CARRA2 input needed).

## Start-up checks (stages 3 and 4)

- `freeze_match: path`: freezing and the eval-mode switch match registered module paths on
  the unwrapped model (DDP-safe; a head's own name such as `EnsPredictionHead_CARRA2`
  cannot match). Without it the legacy matching is used (unchanged for other runs).
- Trainable parameters: stage 3 only `latent_flow.*`; stage 4 the flow frozen and the
  selected decoder parts trainable (error otherwise).
- init_from: the frozen pretrained parts (encoder, JEPA predictor / adapter, decoders,
  flow) must have been loaded (error otherwise).
- Consistency with the source runs (their saved configs): latent levels, registers,
  deep_ssl (incl. `final_identity`), JEPA predictor and `target_norm: none`; stage 4: flow
  architecture of FLOW_RUN.
- Deep SSL: `deep_ssl.final_identity: true` (stages 2-4) makes the deep-SSL loss of the
  final representation supervise the predictor output itself, i.e. the latent that the
  decoder, the latent adapter and the flow consume. A flow with deep SSL without it is
  refused: the JEPA checkpoint must be trained (or fine-tuned) with it.
- Statistics: estimated only for a NEW flow; a trained flow (continued run, load_chkpt,
  stage 4, inference) needs its own statistics (lineage of the file checked), else error.
  Checked on load: HEALPix cell ids and order, sizes, finite values, positive stds, at least
  one active cell, the AE and JEPA checkpoints (file name, size, time).
- Consistency with the source runs also covers the encoder architecture / normalisation,
  latent_cascade and forecast_cascade; an unreadable source config is an error; the same
  checks run at inference.
- EMA validation is off in these configs; the EMA copy now rebuilds the predictor / flow
  buffers and copies the flow statistics.

Without a `latent_flow` block (or `enabled: false`) nothing of this is created or called:
models, losses and training are bit-identical to runs without it.

## Monitoring: `[FLOW-MON]` (train/flow_monitor.py)

`grep FLOW-MON slurm-<jobid>.out` (warnings: `grep 'FLOW-MON\]\[WARN'`). On by default
whenever a `latent_flow` block exists (`train_logging.flow_monitor: {enabled, every}`).

| Report | When | What to look at |
|---|---|---|
| setup | start | flow / sampler / decoder set-up, trainable parameters (only the flow in stage 3), checks: JEPA distance, width vs D, frozen flow, decoder fine-tuning members |
| residual statistics | after the stats pass (or from the file) | s range, channels at the floor (dead latent channels), median \|mu\|/s (bias of Z_hat), R^2 of Z_hat per channel, samples used |
| first training batch | step 1 | shapes, valid-cell fraction, t range, residual moments of the batch |
| step | every `every` steps | FM loss and **skill vs the untrained model** (v=0, ~2; skill < 1 = learning), per t quarter; cos(v_pred, v), rms ratio; **training residual std** (< 1: Z_hat overfits the training years, the flow will be under-dispersive); adaLN-Zero / output weight norms (must grow from 0); grad norm per flow part; stage 4: spread of the decoded training ensemble |
| val | every validation | latent CRPS flow vs gaussian baseline vs deterministic, gains in %, ensemble-mean RMSE, **spread/skill** (1 = calibrated), best CRPS so far; physical CRPS / ensemble-mean MSE per stream and channel; decoded ensemble shape / finite / member spread (first batch) |

Typical diagnoses: skill stays ~1 (flow not learning: lr, frozen, conditioning);
crps_flow >= gaussian baseline (worse than its initialisation); spread/skill < 0.7 with
training residual std < 1 (predictor overfit: `cond_noise_std`, earlier JEPA checkpoint);
output weights still 0 (no update reaches the flow).
