# weathergen-latent-decoder

Train a simple decoder on stored WeatherGenerator latent states and observations, without
installing WeatherGenerator. Needs numpy, torch, zarr and astropy-healpix.

```
pip install packages/latent_decoder
```

| module | what it does |
|---|---|
| `latents.py` | reads the stored states; the only code that knows the storage format |
| `obs.py` | reads WeatherGenerator observation zarr stores; replace it for other data |
| `geometry.py` | HEALPix level-5 cells, neighbours and position features |
| `head.py` | the decoder head: attention over a cell and its 8 neighbours, then an MLP |
| `dataset.py` | pairs each state with the reports in its 6-h window |
| `train_synop.py` | trains and tests a head on SYNOP reports |

```python
from weathergen.latent_decoder.latents import open_latents

lat = open_latents("/ec/weathergen/latents/sdnbfpve-v1-raw/2023")
s = lat.state(lat.bases[0], 1)  # tokens [12288, 2048], registers [64, 2048], window
```

```
python -m weathergen.latent_decoder.train_synop LATENTS OBS OUT \
    --train 2023-01-01T00 2023-09-30T18 --test 2023-10-15T00 2023-12-31T18
```

State k of an init with base time b covers [b + 6h·k, b + 6h·(k+1)). Step 0 is the encoded
source window, whose observations were model inputs, so training and testing use steps 1 to 40.
Test inits must start at least 41 steps (10 days 6 h) after the last training init.

Token c is the HEALPix nested cell c of WeatherGenerator's tokenizer, which uses longitude + 180°
(see `geometry.py`). The `coords` stored by the latent writer before this was fixed are 180° off;
this package does not read them.

Tests: `python -m pytest packages/latent_decoder/tests`.

## Discharge forecasting (CPU inference, CPU or GPU training)

`train_discharge.py` provides three commands: `prepare`, `train`, and `predict`.
The decoder reuses the trainable attention head used for SYNOP, with a default hidden
width of 64. Each target receives its nine separate original 2,048-channel latent
tokens. It does not need observed discharge at forecast time.

The NVE store has hourly `obsvalue_discharge_0` values and an hourly index based at
2016-09-01, rather than the SYNOP index epoch. Targets are arithmetic mean discharge
in m3/s over each state's **half-open six-hour window**, requiring all six hourly
values by default. Negative, non-finite and sentinel observations are excluded.
`--min-hours` can explicitly relax completeness, but changes the target definition.
Step 1 predicts [base + 6h, base + 12h); step 40 predicts [base + 240h, base + 246h).
These are six-hour means, not daily means or instantaneous values.

### 1. Cache original regional tokens

Run from the repository root in a Python 3.12 environment with this package installed:

```bash
export DECODER_PYTHON="$HOME/venvs/discharge/bin/python"
export LATENTS=/lus/h2tcws01/project/weathergen/latents/sdnbfpve-v1-raw
export OBS=/etc/ecmwf/nfs/dh1_home_b/nor2838/sk_data/nve_for_wg.zarr
export CACHE="$HPCPERM/discharge-decoder/regional-tokens-v2/cache"
export OUT="$HPCPERM/discharge-decoder/regional-tokens-v2/model"
export OPENBLAS_NUM_THREADS=4

"$DECODER_PYTHON" -m weathergen.latent_decoder.train_discharge prepare \
    "$LATENTS" "$OBS" "$CACHE"
```

Default extraction uses daily initializations (`--stride 4`) and all steps 1–40.
Use `--stride 1` for every six-hour initialization. For an extraction smoke test,
use a **separate cache** and add `--first 2016-09-01 --last 2016-09-02 --max-inits 2`.
A train smoke test also needs cached initializations inside 2023 and 2024.
Ranges are inclusive for extraction. Repeating extraction skips completed init files;
unfinished files are replaced atomically. Do not have jobs write the same init or
initialize the same cache concurrently. Cache settings must remain unchanged.

Each basin uses its cell and eight neighbours: 55 distinct HEALPix cells for this
archive, with shared cells stored only once. **All 2,048 original float32 values are
preserved unchanged**: no preprocessing normalization, projection, averaging, or
reduced-precision conversion is applied. Only regional token chunks are read,
not global states or register tokens.

Each per-init `.npz` contains `base` (Unix seconds), `tokens` with shape
`[40, 55, 2048]`, and `targets`/`counts` with shape `[40, 244]`. `spec.npz` records
`cells` (original global HEALPix IDs), `nbours` (`[244, 9]` indices into `cells`),
`dim_latent`, lead steps, physical basin catalogue, and data provenance.
Format version **2** rejects the earlier lossy feature caches and checkpoints;
always use a new cache directory, rather than mixing formats.

Physical attributes (area, mean elevation, slope, lake and glacier fractions),
position, calendar and lead are separate metadata inputs. Stored runoff/discharge
climatologies and weather climatologies are not used.

The catalogue contains all 244 locations in this NVE archive. Basin IDs are **not**
assigned: the store does not explicitly associate IDs with coordinates, and row
order must not be assumed. The catalogue samples across the archive to recover
locations missing at its start, requires the advertised basin count, and rejects
unknown locations during target extraction. A different archive may require an
explicit basin-to-location catalogue.

Raw extraction is I/O-bound and should run near the dataset. Full extraction can
take hours, depending on cold/shared storage and queue delays. Cache size is about
18.1 MB per init, 6.6 GB per full year of daily initializations, or 50 GB for the
2,768 available daily inits. This is not a GPU workload.

### 2. Train and evaluate

```bash
"$DECODER_PYTHON" -m weathergen.latent_decoder.train_discharge train "$CACHE" "$OUT" \
    --device cpu --epochs 20
```

Defaults are training 2016-09-01 through 2022, validation 2023, test 2024. Override
with `--train START END --val START END --test START END`, using **exclusive ends**.
The NVE record starts in September 2016, so earlier latent inits are not used.
Entire initialization trajectories must end within their split; the last 10 days
6 hours near each boundary are purged, preventing shared target windows.
All feature and per-basin log-discharge scaling is fitted on training targets only.
Only the separate 19 metadata features are standardized by those feature statistics;
the original token arrays are not modified. Inside the model, trainable LayerNorm,
channel projection and cross-attention learn how to use all nine separate tokens.
Unlike the removed preprocessing projection and averaging, these model parameters
are optimized for discharge and can be changed without rebuilding the cache.
`--hidden` controls the learned attention width and must be divisible by four.
`--batch-size` is a target budget; batches group whole forecast states so tokens
are shared between basins without mixing initialization or lead-time states.
Training minimizes standardized per-basin log1p-discharge MSE. Validation selects
the best epoch with early stopping; test targets never choose an epoch.
Physical predictions use inverse log1p and a zero lower bound; they are not
bias-corrected conditional means.

Outputs:

- `head.pt`: best attention checkpoint, regional cell mapping, catalogue, metadata
  and target normalizers, and configuration.
- `latest.pt`: atomic end-of-epoch continuation checkpoint, including optimizer,
  random states, history, early-stopping state and best weights.
- `scores.json`: validation/test RMSE, MAE, median per-basin NSE and a training-only
  constant log-mean-discharge baseline, by lead. Undefined scores are null.
- `validation_basin_scores.npz`, `test_basin_scores.npz`: per-lead/basin counts,
  error sums and observed moments to reproduce individual-basin scores.
- `validation_predictions/`, `test_predictions/`: one file per init, containing
  `base` (Unix seconds), `steps`, and `[step, basin]` predictions/observations.
- `catalogue.npz`: `[basin, 7]` columns lat, lon, area, mean elevation, slope,
  lake fraction, glacier fraction. `split_inits.json` records actual init membership.

Basins with no complete training targets are explicitly warned about and recorded
with zero `train_counts`; global training target scaling is used for these basins.
Their forecasts are uncalibrated spatial transfer, not calibrated basin forecasts.
Training streams one cached init at a time; it does not load the full cache into RAM.

### 3. Submit through Slurm (optional)

The repository-root `submit_gpu_job.sh` runs a real command rather than sleeping.
It requests **one GPU, one task, eight CPU cores and 32 GB**, retaining the supplied
account, partition, QOS and 14:59 limit. Submit from the repository root. Set
`DECODER_PYTHON` to an environment with the package dependencies installed; GPU
training needs a **CUDA-enabled PyTorch build compatible with the cluster**.
The CPU-only environment used for local validation cannot run CUDA training.
Do not install dependencies in the batch script.

```bash
# Prefer a CPU allocation for extraction. This wrapper also accepts prepare:
sbatch --export=DECODER_PYTHON -- submit_gpu_job.sh prepare "$LATENTS" "$OBS" "$CACHE" \
    --first 2016-09-01 --last 2016-09-30

# After preparing the full cache (including validation and test years):
sbatch --export=DECODER_PYTHON -- submit_gpu_job.sh train "$CACHE" "$OUT" --epochs 20
```

Extraction can be repeated over non-overlapping date ranges or restarted with
the same settings. The 15-minute limit is too short for full-archive extraction.
Use an allowed longer `--time`/QOS or submit sequential extraction chunks.
Training saves the best checkpoint after every validation improvement and the full
continuation state after every completed epoch. Resume into a **fresh output directory**:

```bash
sbatch --export=DECODER_PYTHON --time=06:00:00 -- \
    submit_gpu_job.sh train "$CACHE" "${OUT}-continued" \
    --resume "$OUT/latest.pt" --epochs 20
```

`--epochs` is the total limit, not the number of additional epochs. Keep cache,
split and training settings unchanged. A `latest.pt` continuation restores optimizer,
random and early-stopping state; an interrupted partial epoch is replayed.
To intentionally continue past exhausted validation patience, add
`--no-early-stopping`. This runs toward the total `--epochs` limit, including on
resume, without changing optimizer or random state. `latest.pt` retains the newest
weights while `head.pt` and final evaluation still use the best-validation weights.
Decreasing training loss alone does not demonstrate improved forecast skill.
Older runs only saved `head.pt`. Passing that file to `--resume` continues from its
best epoch and normalizers, but explicitly warns that the optimizer and random
sequence restart and that subsequent unsaved epochs cannot be recovered.
The original best weights are retained if continued training does not improve them.
An interrupted run may have a checkpoint but no final scores. A completed run
produces both validation and test scores. No GPU execution is assumed verified
by successful CPU tests.

For the full daily archive, `submit_discharge_prepare.sh` uses the CPU `gpil`
partition and `nf` QOS: 100 monthly tasks, September 2016 through December 2024,
with at most two running concurrently, two CPU cores and 8 GB per task.
Initialize a **fresh version-2** cache with default steps/completeness first:

```bash
"$DECODER_PYTHON" -m weathergen.latent_decoder.train_discharge --threads 2 prepare \
    "$LATENTS" "$OBS" "$CACHE" --first 2016-09-01 --last 2016-09-01 --max-inits 1
# This archive currently lacks April–December 2022 and 31 March 2022.
# Submit only months with available inits (91 tasks, 2,768 daily inits).
cache_job=$(sbatch --parsable --export=DECODER_PYTHON --array='0-66,76-99%2' -- \
    submit_discharge_prepare.sh "$LATENTS" "$OBS" "$CACHE")
cache_job=${cache_job%%;*}
sbatch --export=DECODER_PYTHON --dependency="afterok:$cache_job" \
    --kill-on-invalid-dep=yes --time=02:00:00 -- \
    submit_gpu_job.sh train "$CACHE" "$OUT" --epochs 20
```

Set `DECODER_PYTHON` to the CUDA-enabled environment before the GPU submission
if extraction uses a different CPU environment. The two-hour training request is
headroom, not a measured runtime: a 15-minute full-data GPU fit is not yet verified,
and training repeatedly reads the feature cache. The GPU job exits as soon as it
finishes. Keep large caches/environments out of quota-limited home/local temporary
storage; scratch is purgeable, so retain final checkpoints in persistent storage.
The explicit environment export and `--` before the script are important with the
ECMWF `sbatch` wrapper: otherwise the Python path may be omitted or decoder options
may be parsed as scheduler options.
If an extraction task fails or times out, the dependent training job will not run.
Re-run failed monthly indices with `--array=INDEX,INDEX%2` and submit a new training
dependency after checking that all monthly extraction tasks succeeded.

### 4. Forecast without the observation store

```bash
"$DECODER_PYTHON" -m weathergen.latent_decoder.train_discharge predict \
    "$OUT/head.pt" "$LATENTS" 2024-06-01T00 "$HOME/sk_data/discharge-forecast.npz"
```

Prediction always loads the compact model on CPU and requires only stored latents
and its checkpoint. Output includes `discharge_m3s` with shape `[step, basin]`,
`steps`, `lat`, `lon`, `train_counts`, and `base`, `valid_start`, `valid_end` as Unix
seconds. It refuses to overwrite an existing forecast. Only load trusted checkpoints.
Future operational use requires producing compatible WeatherGenerator latents first.

### Interpretation and limitations

This is a deterministic latent-only baseline, not a validated operational hydrology
model. Local atmospheric features do not explicitly represent basin snow, soil,
reservoir operations, upstream routing or recent flow. Large basins may need
catchment-weighted/upstream token pooling and temporal latent histories. Compare
against seasonal climatology and discharge persistence before claiming skill;
the supplied constant baseline alone is not sufficient. No uncertainty intervals
are produced.

The backbone was trained on 2016–2022, so those years are not out-of-sample for
WeatherGenerator. The 2024 latents use different input streams from 2023; duplicate
2024-01-01 inits prefer the 2024 archive. Stored 2023 token coordinates remain
ignored. A tiny smoke training run verifies shapes, I/O and numerical execution,
not forecast quality or the absence of all possible source-data leakage.

## Subset the raw hindcast

### Pick cells interactively

Install the `picker` extra and start the Dash app (run these commands from the
repository root, in your Python environment):

```bash
python -m pip install -e './packages/latent_decoder[picker]'
python -m weathergen.latent_decoder.pick_cells
```

Open `http://127.0.0.1:8050` in your browser or in VS Code's integrated browser.
If running remotely, forward port 8050 from VS Code's **Ports** tab and open
the forwarded address instead. Keep the Dash process running while you use it.

The map starts in the global view with **Lasso: add cells** selected. A monochrome
interface frames the bundled Natural Earth land background and coastlines
(1:50 million), with a subdued cell grid and dark selection outlines.
The basemap works offline and stays
aligned when zooming, panning or switching regions. The three dropdowns control
the selection tool, region/area and HEALPix level. Region presets are Globe,
Europe, Northern America, Southern America, Africa, Oceania, Asia and Antarctica.
Oceania wraps across the date line so its Pacific islands remain visible.
Changing region keeps your selected cells; changing level clears the selection
and undo history because cell IDs belong to a specific grid. Levels 0–6 are
available, with the current tokenizer level (5) selected by default.
Click a cell to toggle it, or choose a **Box**
or **Lasso** tool to add or remove cells whose centres are inside the drawn
area. Scroll to zoom and drag in click mode to pan. The toolbar's icon buttons
undo an edit (curved arrow), clear the selection (trash) and save cell IDs
(download arrow). Each button has a tooltip and an accessible label.
Pass `--background /path/to/map.png` to reuse an existing global
equirectangular PNG spanning 180°W to 180°E and 90°N to 90°S, with coastlines
overlaid; no map tiles are fetched.

Click the **Save cell IDs** icon and use the resulting JSON on the machine that has
access to the archive. The export records the selected level's `nside` and
global cell IDs. The current raw hindcast exporter accepts only level 5;
other levels are for archives with a matching grid:

```bash
python -m weathergen.latent_decoder.subset \
    /ec/weathergen/latents/sdnbfpve-v1-raw \
    "$HPCPERM/hindcast-custom" \
    --cells-file healpix-cells.json
```

### Publish the picker on Render

The picker remains part of this WeatherGenerator package. Render runs its Dash
server with Gunicorn; the picker-only requirements avoid installing the training
stack. No database or access to hindcast data is needed.

1. Commit and push the picker source, `picker_assets`, map data, and deployment
    files (including the repository-root [`render.yaml`](../../render.yaml)) to a
    branch in a repository you can connect to Render. A fork works; uncommitted
    local files are not included in a Render build.
2. Sign in to Render, connect the repository and create a **Blueprint**. Select
    that branch and keep the default **Blueprint Path**, `render.yaml`.
3. Review the service: `weathergen-cell-picker`, Python, Frankfurt, **Free**.
   Deploy it and use the exact HTTPS `onrender.com` URL Render assigns. The service
   name is a requested name, not a reservation of that exact subdomain.

The package-level [`render.yaml`](render.yaml) remains available for existing
Blueprints that use `packages/latent_decoder/render.yaml`; both Blueprints describe
the same service. Keep their settings in sync when changing the deployment.

The Blueprint sets the root directory to `packages/latent_decoder` and installs
`requirements-picker.txt`, then runs the production smoke tests before starting
the service. Its Gunicorn factory serves the same interface,
styles and bundled coastlines as the local launcher. One worker and two threads
share the geometry cache. Each visitor's selection and undo history remain in
their own browser session.

No Render API key, database, persistent disk, map-tile token or archive credentials
are needed. Render supplies `PORT` and HTTPS. The health check requests `/`, and the
bundled stylesheet is served at `/picker-assets/picker.css`.

Free web services sleep after 15 minutes without traffic and can take about a
minute to wake up. Free instance hours, bandwidth and build limits also apply;
check [Render's current free-plan documentation](https://render.com/docs/free).

To test the production entry point locally, run from this package directory:

```bash
python -m pip install -r requirements-picker.txt
gunicorn --chdir src 'weathergen.latent_decoder.pick_cells:create_server()' \
    --bind 127.0.0.1:8050 --workers 1 --threads 2 --timeout 120
```

To smoke-test the WSGI factory, Dash endpoints and bundled stylesheet with only the
production dependencies installed, run from this package directory:

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_picker_deployment.py -v
```

### Subset to a latitude–longitude box

Run on a CPU near the archive, with this package installed:

```bash
python -m weathergen.latent_decoder.subset \
    /ec/weathergen/latents/sdnbfpve-v1-raw \
    "$HPCPERM/hindcast-norway" \
    --south 57 --north 72 --west 4 --east 32
```

The source can also be one year or a single run directory (use a single run for
a smoke test). The output directory must not exist. This is a raw-archive
exporter, not a converter for the yearly fp16 stores.

Selection includes token **centres** on the box boundaries, not all cells
intersecting the box. Longitudes may use either -180–180 or 0–360; west-to-east
intervals can cross the dateline (`--west 170 --east -170`). A 360-degree span
selects all longitudes. Invalid boxes and boxes containing no token centres fail
explicitly. Selection uses the tokenizer's geographic HEALPix geometry, never
the potentially mislabelled stored coordinates.

The output preserves year/run paths, rank ZIP names, initializations, all lead
steps, group attributes, dtypes, codecs and **exact original chunk shapes**,
including `(768, 256, 1)` token chunks even for regions smaller than 768 cells.
All `prediction` arrays are reduced along their first (cell) axis, with tokens
in original global-ID order. Values are not normalized, averaged or cast.
Registers, class tokens and time intervals are unchanged. Only source chunks
needed for the selected cells are decoded; the full global state is not loaded.
Each ZIP's root `spatial_subset` attribute records the selection method, bounds
(if used), global cell IDs and authoritative geographic latitude/longitude centres. Stored `prediction/coords`
are copied unchanged for the selected rows, including any source labelling errors.

Run manifests contain new file sizes/checksums and source-manifest provenance;
source checksums are not reused for modified ZIPs. Completed runs
are published atomically. An interrupted export may leave completed runs in its
output directory; use a fresh destination for a retry. The full archive can take
hours and no GPU is needed.

These regional raw ZIPs have a smaller spatial axis and are intended for direct
Zarr access; the existing `open_latents` reader requires the full global grid.

For the full archive, `submit_subset_europe.sh` submits one CPU array task per
year (2016–2024), with at most two years running concurrently. It uses the
repository's `.venv` Python environment created by uv and writes to
`$HPCPERM/hindcast-europe`. Set
`HPCPERM` to persistent project storage with enough free quota (budget several
terabytes), then submit from the repository root:

```bash
cd /home/nor2838/repos/WeatherGenerator
sbatch submit_subset_europe.sh
```

The script requests six hours per year; confirm that this time limit and the
account/QOS in its Slurm directives are allowed for your project. Adjust the
array concurrency (`%2`) if needed to limit load on shared storage. Failed tasks
can leave completed runs in that year's output directory, so retry them using a
fresh output root rather than rerunning into existing output.

Test the exporter: `python -m pytest packages/latent_decoder/tests/test_subset.py`.
