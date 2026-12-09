"""NVE targets, unchanged regional tokens, and observation-independent features."""

import logging

import numpy as np
from weathergen.latent_decoder import geometry
from weathergen.latent_decoder.head import Head
from weathergen.latent_decoder.latents import STEP
from weathergen.latent_decoder.obs import ObsStore

LOGGER = logging.getLogger(__name__)
PHYSICAL = ["area", "ele_mt_sav", "slp_dg_sav", "lka_pc_sse", "gla_pc_sse"]
CHANNEL = "obsvalue_discharge_0"


class DischargeStore(ObsStore):
    """Six-hour arithmetic means of valid hourly discharge, in m3/s."""

    def __init__(self, path):
        super().__init__(path, channels=[CHANNEL], geoinfos=PHYSICAL)

    def catalogue(self):
        """Recover locations, not unverified basin-ID/row-order associations.

        Sample across the archive because some basins are absent at its beginning.
        Every observation used later must match this catalogue.
        """
        z = self._store()
        names = list(z["data"].attrs["colnames"])
        cols = [names.index(c) for c in ["lat", "lon", *PHYSICAL]]
        locations = {}
        n = z["data"].shape[0]
        for i in np.linspace(0, max(0, n - 8192), 25, dtype=int):
            block = z["data"][i : i + 8192][:, cols]
            for row in np.unique(block, axis=0):
                if not np.isfinite(row).all() or (np.abs(row) > 1e30).any():
                    raise ValueError(f"invalid physical basin metadata at {row[:2]}")
                key = tuple(row[:2])
                if key in locations and not np.array_equal(locations[key], row):
                    raise ValueError(f"physical attributes change at {key}")
                locations[key] = row
        expected = len(z.attrs["basin_ids"])
        if len(locations) != expected:
            raise ValueError(
                f"found {len(locations)} locations but {expected} basin IDs; "
                "an explicit basin-to-location catalogue is required"
            )
        return np.array([locations[k] for k in sorted(locations)], dtype=np.float32)

    def targets(self, start, end, catalogue, min_hours=6):
        if end - start != STEP:
            raise ValueError("discharge targets require a six-hour window")
        obs = self.window(start, end)
        lookup = {tuple(row[:2]): i for i, row in enumerate(catalogue)}
        sums = np.zeros(len(catalogue), dtype=np.float64)
        counts = np.zeros(len(catalogue), dtype=np.int64)
        seen = set()
        for t, lat, lon, q in zip(
            obs["times"], obs["lat"], obs["lon"], obs["values"][:, 0], strict=True
        ):
            key = (lat, lon)
            if key not in lookup:
                raise ValueError(f"uncatalogued basin at {key}")
            i = lookup[key]
            hour = t.astype("datetime64[h]")
            if t != hour:
                raise ValueError(f"expected hourly NVE timestamps, got {t}")
            if (i, hour) in seen:
                raise ValueError(f"duplicate discharge at {key}, {t}")
            seen.add((i, hour))
            if np.isfinite(q) and 0 <= q < 1e30:
                sums[i] += q
                counts[i] += 1
        values = np.full(len(catalogue), np.nan, dtype=np.float32)
        ok = counts >= min_hours
        values[ok] = sums[ok] / counts[ok]
        return values, counts


def regional_cells(catalogue):
    """Global cell IDs and [basin, 9] indices into that deduplicated regional array."""
    cells = geometry.cell_of(catalogue[:, 0], catalogue[:, 1])
    neighbourhood = geometry.neighbours()[cells]
    unique, inverse = np.unique(neighbourhood, return_inverse=True)
    return unique, inverse.reshape(len(catalogue), 9)


def regional_tokens(latents, base, step, cells):
    """Original token values: no normalization, projection, averaging or dtype reduction."""
    tokens, window = latents.read_tokens(base, step, cells)
    if tokens.ndim != 2 or tokens.shape[0] != len(cells) or tokens.dtype != np.float32:
        raise ValueError(
            f"expected float32 [cell, channel] tokens, got {tokens.shape}, {tokens.dtype}"
        )
    if not np.isfinite(tokens).all():
        raise ValueError(f"non-finite latents at {base}, step {step}")
    if window != (base + STEP * step, base + STEP * (step + 1)):
        raise ValueError(f"unexpected forecast window: {window}")
    return tokens


def features(base, steps, catalogue):
    """[step, basin, 19] metadata only; latent channels remain separate and unchanged."""
    times = base + STEP * np.asarray(steps) + np.timedelta64(3, "h")
    years = times.astype("datetime64[Y]")
    phase = (times - years.astype("datetime64[s]")) / (
        (years + np.timedelta64(1, "Y")).astype("datetime64[s]") - years.astype("datetime64[s]")
    )
    daily = (times - times.astype("datetime64[D]")) / np.timedelta64(1, "D")
    lead = np.asarray(steps) / 40
    calendar = np.stack(
        [
            np.sin(2 * np.pi * phase),
            np.cos(2 * np.pi * phase),
            np.sin(4 * np.pi * phase),
            np.cos(4 * np.pi * phase),
            np.sin(2 * np.pi * daily),
            np.cos(2 * np.pi * daily),
            lead,
            lead**2,
        ],
        axis=1,
    )
    metadata = np.concatenate(
        [
            geometry.position_features(
                catalogue[:, 0],
                catalogue[:, 1],
                geometry.cell_of(catalogue[:, 0], catalogue[:, 1]),
            ),
            np.log1p(np.maximum(catalogue[:, 2:], 0)),
        ],
        axis=1,
    )
    shape = (len(steps), len(catalogue))
    return np.concatenate(
        [
            np.broadcast_to(metadata, (*shape, metadata.shape[1])),
            np.broadcast_to(calendar[:, None], (*shape, calendar.shape[1])),
        ],
        axis=-1,
    ).astype(np.float32)


class DischargeHead(Head):
    """Trainable attention over nine separate original tokens; reuse the SYNOP head."""

    def __init__(self, n_features, hidden=64, dim_latent=2048):
        super().__init__(n_features, n_out=1, dim_latent=dim_latent, dim=hidden, heads=4)

    def forward(self, tokens, nbours, features):
        return super().forward(tokens, nbours, features).squeeze(-1)
