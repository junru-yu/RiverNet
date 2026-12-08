# RiverNet

RiverNet uses a Recurrent Graph Convolution Network (RGCN) to estimate monthly streamflow across Europe.

The network is pretrained to reproduce GloFAS discharge and then fine-tuned on
gauge observations. Pretraining gives the model a physically plausible starting
point over the whole river network; fine-tuning moves it towards observed
discharge in the basins that have gauges, so that it can afterwards be applied to
basins that have none.

The study area is Europe, partitioned by the level 3 HydroBASINS basins (34
basins). The river network inside a basin is discretised into segments of the
major rivers, between a few hundred and about eleven thousand per basin. The
inputs are 12 monthly dynamic variables and 14 static catchment attributes.
The prediction target is river discharge in m³/s. Because discharge varies
widely across river segments, training uses area-normalised discharge in mm/day,
computed using each segment's upstream drainage area. These values are log
transformed and standardised for training. Predictions are then converted back
to m³/s for evaluation and reporting. The simulation period runs from January
1982 to December 2022.

What is in each folder:

- `1. assets` the technical workflow figure
- `2. environment` conda environment files and the local `river_dl` package
- `3. data_prep_code` the scripts that build the input data set
- `4. example` one prepared basin, as a format reference
- `5. model` training and evaluation code
- `6. result_analysis` trend statistics and the numbers quoted in the text
- `7. plot_code` the figure scripts

## 1. Workflow

Technical workflow figure: `1. assets/model.png`

Four steps. Data preparation builds, for each basin, one table of segment scale
monthly predictors, one table of gauge observations and one upstream distance
matrix. The network is trained in two stages, pretraining against GloFAS over
every segment and then fine-tuning against observations. Fine-tuning is run
three ways, leave one basin out cross validation, a single shared model over all
basins, and one dedicated model per gauged basin. The predictions feed the trend
analysis and the maps.

## 2. Environment

Create the Python environment from the repository root, then activate it:

    conda env create -f "2. environment/RiverNet.yml" -n RiverNet
    conda activate RiverNet

With the environment active, install the local `river_dl` package required by
the model. Pass the path to the package directory, which contains `setup.py`.

    pip install "D:\dr\WRR\RiverNet\2. environment\utils\river_dl"

If your checkout is in another location, use its absolute path. You can also
install from the repository root with:

    pip install "2. environment/utils/river_dl"

Verify that the active Python environment can import the package:

    python -c "import river_dl; print(river_dl.__file__)"

R environment, for data preparation and for the figures:

    conda env create -f "2. environment/r_env.yml" -n r423_env
    conda activate r423_env

The Python environment pins Python 3.11, PyTorch 2.1.1 (CPU build), pandas,
pyarrow, xarray, scipy, scikit-learn and matplotlib, and it does not need
TensorFlow. Data preparation additionally needs geopandas, shapely, pyproj,
rasterio and cdsapi, which are not part of the training export; the R scripts
need terra, sf, exactextractr, ncdf4 and arrow, which `r_env.yml` provides. Every
script keeps its paths as constants at the top of the file, so edit them before
running.

## 3. Data preparation

Sources are HydroBASINS level 3 and level 12, HydroRIVERS v10, ERA5-Land monthly
fields, GLOBMAP LAI, GSDE soil attributes, a global groundwater table depth,
CEMS-GloFAS v4 discharge and gauge records.

The Python scripts run in this order:

- `basin_prep.py` selects the level 3 basins that intersect Europe and writes one
  folder per basin holding the clipped river network (`major_rivers.shp`) and the
  basin polygon.
- `lev03_data_prep.py` builds the topology table of each basin from HydroRIVERS
  and the level 12 basins, with seg_id_nat, next_seg_id, seg_length, main_river,
  basin_id, next_basin_id, basin_area and stream order, and stores it as
  `<basin_id>_input.parquet`.
- `adjancency_matrix.py` computes the upstream, downstream and up-downstream
  distances between all segments of a basin and writes
  `distance_matrix_major.npz`. The model uses the upstream matrix, row normalised
  so that every row sums to one.
- `download_glofas_batch.py` downloads GloFAS v4 daily discharge through the CDS
  API. Requests are issued one month at a time, because the published valid
  dates are only defined per month, and an interrupted run resumes where it
  stopped.
- `monthly_mean_glofas.py` aggregates the daily fields to monthly means.

The R scripts then attach the variables to the same parquet, one group each:

- `add_discharge.R` samples the monthly GloFAS field onto every segment
  (`discharge`), which is the pretraining target.
- `add_era5.R` extracts the ERA5-Land fields by zonal statistics, pev, tp, sro,
  ssro, t2m, u10, v10, sd, lblk and the four soil temperature layers, together
  with ssrd, GLOBMAP LAI, DEM and the groundwater table depth as static
  attributes.
- `add_sm_soil.R` adds daily soil moisture aggregated to monthly means (`sm`) and
  the GSDE soil attributes.
- `add_length_area.R` adds seg_length and basin_area.
- `add_upland_area.R` adds the upstream contributing area of every segment.
- `add_Q_obs.R` attaches gauges to segments: the nearest segment within a distance
  threshold, then an area consistency check between the gauge catchment and the
  upstream area of the segment, then deduplication. The output is
  `Q_observations.csv`.

## 4. Example basin

`4. example/eu_monthly_lev03_prep/2030005690` is one finished basin and shows the
format the model expects. One folder per basin, named after the basin id, with
three files:

- `2030005690_input.parquet` one row per segment and month. Columns are date,
  seg_id_nat, the 12 dynamic variables (pev, sro, ssro, t2m, tp, u10, v10, lai,
  gw, sd, ssrd, sm), the 14 static attributes (DRAINAGE, IL, NONSOIL, PHASE1,
  PHASE2, REF_DEPTH, ROOTS, SWR, AWC_CLASS, T_TEXTURE, dem, seg_length,
  basin_area, upland_area) and GloFAS discharge. This basin has 1448 segments and
  492 months, 712,416 rows.
- `Q_observations.csv` with columns seg_id_nat, date, Q_obs, station_id.
- `distance_matrix_major.npz` with the arrays upstream, downstream, updown and
  rowcolnames.

Anything else the preparation steps may leave in the folder, such as the zarr
intermediates or a second copy of the distance matrix under another name, is not
read by the model and can be deleted.

## 5. Model

`5. model/rgcn_loo_ft.py` is the main script. At every time step the static
attributes are concatenated with the dynamic variables of the segment, one graph
convolution aggregates the neighbours through the normalised upstream matrix, a
GRU carries the state between months, and a linear head produces specific
discharge. Sequences are 12 months long, the hidden state has 64 units, and
pretraining and fine-tuning run for 30 epochs each.

Fine-tuning keeps the pretrained behaviour with three regularisers: GloFAS replay
over all basins, an L2-SP penalty on the recurrent body, and a smaller learning
rate for the body than for the head.

Three experiments are reported:

- Part 1 leave one basin out cross validation over the gauged basins, which
  measures how well the model transfers to a basin without observations.
- Part 2 a single shared model fine-tuned on all gauged basins, used to predict
  the ungauged basins.
- Part 3 one dedicated model per gauged basin, fine-tuned on that basin only.
  This is the main result. It uses the basin's own observations, so it is an upper
  reference rather than an ungauged basin estimate, and the metrics are reported
  separately for the train, validation and test periods.

Every basin is written once to the predictions directory, gauged basins from their
Part 3 model and ungauged basins from the Part 2 shared model.

Running:

    cd "5. model"
    python rgcn_loo_ft.py
    python rgcn_loo_ft.py --run-name my_run
    python rgcn_loo_ft.py --pretrain-dir /path/to/pretrain_run
    python rgcn_loo_ft.py --fresh

`--fresh` ignores every cached fold and model. Otherwise a finished fold is
reused only while the configuration stamp stored next to it still matches the
current settings, so changing a constant retrains instead of quietly reporting
the numbers of the previous run. Predictions, the metrics table and `run.log`
land in the run directory under `OUTPUT_BASE`, and cached tensors go to
`OUTPUT_BASE/cache`.

Three ablations reuse the same code through a thin wrapper:

- `rgcn_loo_ft_nograph.py` removes the graph convolution.
- `rgcn_loo_ft_nopretrain.py` skips the GloFAS pretraining stage.
- `rgcn_loo_ft_pretrainonly.py` trains against GloFAS only.

## 6. Trend analysis

`6. result_analysis/mk_trend.py` aggregates the predictions to annual, or
seasonal, values per segment and tests each series with the Mann-Kendall test,
using both the original statistic and the Hamed and Rao variance correction for
serial correlation. It reports the Sen slope with its 95 percent confidence
interval, in m3/s per decade and in percent per decade, and applies a
Benjamini-Hochberg correction across segments. Segments shorter than 35 years are
skipped by default.

    python mk_trend.py
    python mk_trend.py --vars Q_pred
    python mk_trend.py --agg all
    python mk_trend.py --selftest

The output is `mk_trend_results.csv`, one row per segment, variable and period.

`6. result_analysis/mk_numbers.py` turns that table into the numbers quoted in the
text: the cross tabulation of significance and direction, the Sen slope quantiles
and the 41 year cumulative change, the effect sizes inside the significant
segments, the per basin counts, and the segment counts before and after the FDR
correction.

## 7. Figures

All figure scripts are in R and read the outputs of the previous two steps:

- `eu_mk_trend_map.R` annual Sen slope and significance per segment, in ETRS89
  Lambert azimuthal projection, with non-significant segments drawn as thin grey
  lines.
- `eu_mk_season_trend_map.R` the same map for the four seasons in a 2x2 layout.
- `discharge_all_season_mean.R` seasonal mean discharge per segment, all models
  side by side.
- `discharge_ts_3models_2seg.R` monthly discharge time series for RiverNet, the
  LSTM baseline and the no-pretraining ablation at two example segments.
- `timeseries_all_seg.R` monthly discharge time series at several gauge stations,
  with observations, GloFAS and predictions in the same panel.
- `seg_mean_one_basin.R` mean discharge of every segment inside one basin.

## 8. What is not included

Not all analysis and figure scripts used for the manuscript are included in this
repository. The parts left out are mainly figure assembly scripts that depend on
intermediate products and layout templates still under revision, and they contain
no method of their own.

## 9. Contact

Corresponding author and citation details are given in the manuscript.
