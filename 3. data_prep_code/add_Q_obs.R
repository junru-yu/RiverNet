#!/usr/bin/env Rscript
# "Match stream gauges to river segments by distance and drainage area, then join monthly discharge observations."

suppressPackageStartupMessages({
  library(sf)
  library(arrow)
  library(data.table)
})

# Configuration (edit as needed)

# Maximum distance from a station to its nearest river segment.
MAX_DIST_M       <- 1000

AREA_ERR_OK      <- 0.20      # area error <= 20%: no action
AREA_ERR_BAD     <- 0.30      # only errors above 30% can be dropped
DIST_TOL_M       <- 800       # Apply rejection rules beyond this distance in meters.
PRINT_MAX_DIST_M <- 1000     # Maximum distance for printing individual rejected matches.

DROP_NO_STATION_AREA <- TRUE  # Drop distant matches when station area is missing.
DROP_NO_REACH_AREA   <- TRUE  # Drop distant matches when segment upstream area is missing.

OBS_AREA_COL     <- "basin_area"                                    # station area column in the obs feather
REACH_AREA_COLS  <- c("upland_area", "upland", "UPLAND_SKM", "uparea")  # segment upstream area columns in the input parquet
SEG_COL          <- "seg_id_nat"                                    # segment id column

# Helper functions

load_input_file <- function(base_path, basin_id) {
  # basin folders are named by id (for example 2040005130); input file {id}_input.parquet
  parquet_file <- file.path(base_path, basin_id,
                            paste0(basin_id, "_input.parquet"))
  if (file.exists(parquet_file)) {
    return(as.data.table(read_parquet(parquet_file)))
  }
  return(NULL)
}


# first column present in a data.table (upland_area / upland / UPLAND_SKM)
pick_col <- function(dt, candidates) {
  hit <- candidates[candidates %in% names(dt)]
  if (!length(hit)) return(NULL)
  hit[1]
}


# empty result (keeps the column layout consistent)
empty_mapping <- function() {
  data.table(station_id   = character(),
             seg_id_nat   = numeric(),
             distance_m   = numeric(),
             station_area = numeric(),
             upland_area  = numeric(),
             area_err     = numeric(),
             rule         = character(),
             drop         = logical())
}


# build a "segment id -> upstream area" lookup from input_data
make_reach_area <- function(input_data, seg_col) {
  if (is.null(input_data) || !nrow(input_data) || !seg_col %in% names(input_data)) {
    return(NULL)
  }
  up_col <- pick_col(input_data, REACH_AREA_COLS)
  if (is.null(up_col)) {
    cat(sprintf("  [!] no upstream area column in the input parquet (tried: %s), skipping the area filter\n",
                paste(REACH_AREA_COLS, collapse = " / ")))
    return(NULL)
  }
  reach_area <- unique(input_data[!is.na(get(up_col)),
                                  .(seg_id_nat = as.numeric(get(seg_col)),
                                    upland_area = as.numeric(get(up_col)))])
  # one value per segment (duplicates should not happen)
  reach_area <- reach_area[, .(upland_area = upland_area[1]), by = seg_id_nat]
  cat(sprintf("  segment upstream area column: %s (%d segments have a value)\n", up_col, nrow(reach_area)))
  reach_area
}


match_stations_to_rivers <- function(rivers_sf, stations_sf, reach_area_dt = NULL,
                                     max_dist_m = MAX_DIST_M, basin_id = "",
                                     verbose = TRUE) {
  tag <- if (nzchar(basin_id)) sprintf("[basin %s] ", basin_id) else ""

  # project to EPSG:3035 (European equal-area) to work in metres
  rivers_proj   <- st_transform(rivers_sf, 3035)
  stations_proj <- st_transform(stations_sf, 3035)

  # Step 1: nearest segment per station
  nearest_idx <- st_nearest_feature(stations_proj, rivers_proj)
  distances   <- as.numeric(
    st_distance(stations_proj, rivers_proj[nearest_idx, ], by_element = TRUE)
  )

  # station area stays on the station row (no id join, so equal ids across countries cannot clash)
  station_area <- if (OBS_AREA_COL %in% names(stations_proj)) {
    as.numeric(stations_proj[[OBS_AREA_COL]])
  } else {
    rep(NA_real_, nrow(stations_proj))
  }

  matches <- data.table(
    station_id   = as.character(stations_proj$id),
    seg_id_nat   = as.numeric(rivers_proj$HYRIV_ID[nearest_idx]),
    distance_m   = distances,
    station_area = station_area
  )

  matches <- matches[distance_m <= max_dist_m]
  if (nrow(matches) == 0) {
    if (verbose) {
      cat(sprintf("%sno candidate match within %s m\n", tag,
                  format(max_dist_m, big.mark = ",")))
    }
    return(list(mapping = empty_mapping(), n_cand = 0L, n_keep0 = 0L,
                n_drop = 0L, n_bad = 0L, n_no_station_area = 0L,
                n_no_reach_area = 0L, n_marginal = 0L))
  }

  # Step 2: join the segment upstream area
  if (!is.null(reach_area_dt) && nrow(reach_area_dt)) {
    # Join upstream area by segment ID.
    matches <- merge(matches, reach_area_dt, by = "seg_id_nat",
                     all.x = TRUE, sort = FALSE)
  } else {
    matches[, upland_area := NA_real_]
  }

  # relative area error: |segment upstream area - station area| / station area
  # Use base R conditionals to classify relative area errors.
  ok_area <- is.finite(matches$station_area) & matches$station_area > 0
  matches[, area_err := ifelse(ok_area,
                               abs(upland_area - station_area) / station_area,
                               NA_real_)]

  matches[, rule := ifelse(!ok_area, "no_station_area",
                    ifelse(!is.finite(upland_area), "no_reach_area",
                    ifelse(!is.finite(area_err), "bad",
                    ifelse(area_err <= AREA_ERR_OK, "ok",              # <=20%: no action
                    ifelse(area_err <= AREA_ERR_BAD, "marginal",       # 20-30%: keep
                           "bad")))))]                                 # >30%

  # Step 3: apply the area rules to decide what to drop
  matches[, drop := FALSE]
  matches[rule == "bad" & distance_m > DIST_TOL_M, drop := TRUE]
  if (DROP_NO_STATION_AREA) {
    matches[rule == "no_station_area" & distance_m > DIST_TOL_M, drop := TRUE]
  }
  if (DROP_NO_REACH_AREA) {
    matches[rule == "no_reach_area" & distance_m > DIST_TOL_M, drop := TRUE]
  }

  stats <- list(
    n_cand           = nrow(matches),
    n_drop           = matches[, sum(drop)],
    n_bad            = matches[rule == "bad" & drop == TRUE, .N],
    n_no_station_area = matches[rule == "no_station_area" & drop == TRUE, .N],
    n_no_reach_area  = matches[rule == "no_reach_area" & drop == TRUE, .N],
    n_marginal       = matches[rule == "marginal", .N]
  )

  # Step 4: print the dropped matches
  if (verbose) {
    dropped <- matches[drop == TRUE]
    if (nrow(dropped)) {
      setorder(dropped, distance_m)
      for (i in seq_len(nrow(dropped))) {
        d <- dropped[i]
        if (d$distance_m > PRINT_MAX_DIST_M) next     # Skip individual reports beyond the print distance limit.
        if (d$rule == "bad") {
          cat(sprintf(paste0("%sstation %s: area error above 30%% and distance above 500 m",
                             " (station %.1f km2, segment %.1f km2, error %.1f%%, distance %.0f m) -> drop\n"),
                      tag, d$station_id, d$station_area, d$upland_area,
                      100 * d$area_err, d$distance_m))
        } else if (d$rule == "no_station_area") {
          cat(sprintf("%sstation %s has no area, distance above 500 m (distance %.0f m) -> drop the match\n",
                      tag, d$station_id, d$distance_m))
        } else if (d$rule == "no_reach_area") {
          cat(sprintf("%sstation %s: its segment has no upstream area, distance above 500 m (distance %.0f m) -> drop\n",
                      tag, d$station_id, d$distance_m))
        }
      }
      n_hidden <- dropped[distance_m > PRINT_MAX_DIST_M, .N]
      if (n_hidden > 0) {
        cat(sprintf("%s%d more dropped matches are farther than %s m and are not listed\n",
                    tag, n_hidden, format(PRINT_MAX_DIST_M, big.mark = ",")))
      }
    }
  }

  # Step 5: drop the rejected matches, then deduplicate one to one
  kept <- matches[drop == FALSE]
  if (verbose) {
    errs    <- matches$area_err[is.finite(matches$area_err)]
    med_err <- if (length(errs)) sprintf("%.1f%%", 100 * median(errs)) else "NA"
    cat(sprintf(paste0("%scandidates %d -> dropped %d (area error >30%% and >500m: %d; ",
                       "no station area and >500m: %d; no segment area and >500m: %d) ",
                       "-> kept %d (20-30%% kept: %d; median area error %s)\n"),
                tag, stats$n_cand, stats$n_drop, stats$n_bad,
                stats$n_no_station_area, stats$n_no_reach_area,
                nrow(kept), stats$n_marginal, med_err))
  }
  if (nrow(kept) == 0) {
    return(c(list(mapping = empty_mapping(), n_keep0 = 0L), stats))
  }

  # Step 1: each station -> nearest segment
  kept <- kept[!is.na(seg_id_nat)]
  setorder(kept, distance_m)
  kept <- kept[!duplicated(station_id)]

  # Step 2: each segment -> only the nearest station
  setorder(kept, distance_m)
  kept <- kept[!duplicated(seg_id_nat)]

  if (verbose) {
    cat(sprintf("%safter deduplication: %d station to segment matches\n", tag, nrow(kept)))
  }

  c(list(mapping = kept, n_keep0 = nrow(kept)), stats)
}


# Process one basin.

process_one_basin <- function(basin_id, idx, n_basins,
                              river_shp_base, input_prep_dir,
                              obs_data, station_sf, station_coords_dt) {

  t0 <- proc.time()
  empty_df   <- data.table(seg_id_nat = integer(), date = character(),
                           Q_obs = numeric(), station_id = character())

  # Input files
  input_data <- load_input_file(input_prep_dir, basin_id)

  river_shp   <- file.path(river_shp_base, basin_id, "major_rivers.shp")
  output_file <- file.path(input_prep_dir, basin_id, "Q_observations.csv")

  if (is.null(input_data)) {
    return(list(ok = FALSE, n_match = 0, n_rec = 0, n_drop = 0L, n_bad = 0L,
                n_no_station_area = 0L, n_no_reach_area = 0L))
  }
  if (!file.exists(river_shp)) {
    cat(sprintf("[%d/%d] %s: segment file not found, skipping\n", idx, n_basins, basin_id))
    return(list(ok = FALSE, n_match = 0, n_rec = 0, n_drop = 0L, n_bad = 0L,
                n_no_station_area = 0L, n_no_reach_area = 0L))
  }

  # Convert monthly dates to the Date type.
  input_data[, date := as.character(as.Date(date))]

  # the segment id column is fixed to seg_id_nat
  if (!SEG_COL %in% names(input_data)) {
    cat(sprintf("[%d/%d] %s: no %s column, skipping\n", idx, n_basins, basin_id, SEG_COL))
    return(list(ok = FALSE, n_match = 0, n_rec = 0, n_drop = 0L, n_bad = 0L,
                n_no_station_area = 0L, n_no_reach_area = 0L))
  }
  seg_col <- SEG_COL

  # Segment upstream area (from {basin}_input.parquet)
  reach_area <- make_reach_area(input_data, seg_col)

  # Read the segment geometries
  rivers_sf <- st_read(river_shp, quiet = TRUE)
  if (is.na(st_crs(rivers_sf))) st_crs(rivers_sf) <- 4326

  # Quick bbox filter for nearby stations
  bb     <- st_bbox(rivers_sf)
  margin <- 0.1
  mask   <- station_coords_dt[,
              X >= (bb["xmin"] - margin) & X <= (bb["xmax"] + margin) &
              Y >= (bb["ymin"] - margin) & Y <= (bb["ymax"] + margin)]
  local_idx <- which(mask)

  if (length(local_idx) == 0) {
    fwrite(empty_df, output_file)
    cat(sprintf("[%d/%d] %s: no nearby stations\n", idx, n_basins, basin_id))
    return(list(ok = FALSE, n_match = 0, n_rec = 0, n_drop = 0L, n_bad = 0L,
                n_no_station_area = 0L, n_no_reach_area = 0L))
  }

  local_stations <- station_sf[local_idx, ]

  # Spatial match: station to segment (max MAX_DIST_M, with the area rules)
  mres    <- match_stations_to_rivers(rivers_sf, local_stations, reach_area,
                                      max_dist_m = MAX_DIST_M, basin_id = basin_id)
  mapping <- mres$mapping

  if (nrow(mapping) == 0) {
    fwrite(empty_df, output_file)
    cat(sprintf("[%d/%d] %s: no match left after the area and distance rules (%d dropped)\n",
                idx, n_basins, basin_id, mres$n_drop))
    return(list(ok = FALSE, n_match = 0, n_rec = 0,
                n_drop = mres$n_drop, n_bad = mres$n_bad,
                n_no_station_area = mres$n_no_station_area,
                n_no_reach_area = mres$n_no_reach_area))
  }

  # Vectorised join of the observations
  # 1) (seg_id, date) pairs of the matched segments in input_data
  seg_ids_set <- mapping$seg_id_nat
  river_dates <- unique(
    input_data[get(seg_col) %in% seg_ids_set, .(seg_id_nat = get(seg_col), date)]
  )

  # 2) join the station mapping: seg_id_nat -> station_id
  river_station <- merge(river_dates,
                         mapping[, .(seg_id_nat, station_id)],
                         by = "seg_id_nat",
                         allow.cartesian = FALSE)

  # 3) only the matched stations (station_id as character, to match mapping)
  matched_ids <- unique(mapping$station_id)
  obs_subset  <- obs_data[as.character(id) %in% matched_ids,
                          .(station_id = as.character(id), date, Q_obs = value)]

  # 4) join the observed values (inner join)
  result <- merge(river_station, obs_subset,
                  by = c("station_id", "date"),
                  all = FALSE)

  # Save
  result <- result[, .(seg_id_nat, date, Q_obs, station_id)]
  setorder(result, seg_id_nat, date)
  fwrite(result, output_file)

  n_rec   <- nrow(result)
  elapsed <- (proc.time() - t0)["elapsed"]
  cat(sprintf("[%d/%d] %s: %d segment matches (%d dropped), %s records (%.1fs)\n",
              idx, n_basins, basin_id,
              nrow(mapping), mres$n_drop, format(n_rec, big.mark = ","), elapsed))

  return(list(ok = TRUE, n_match = nrow(mapping), n_rec = n_rec,
              n_drop = mres$n_drop, n_bad = mres$n_bad,
              n_no_station_area = mres$n_no_station_area,
              n_no_reach_area = mres$n_no_reach_area))
}


# Main workflow

main <- function() {
  cat("starting basin data processing (R optimised)...\n")
  cat(sprintf("start time: %s\n", format(Sys.time(), "%Y-%m-%d %H:%M:%S")))
  cat(sprintf("matching rules: distance <= %s m; area error <= %.0f%% is kept, > %.0f%% with distance > %s m is dropped;\n",
              format(MAX_DIST_M, big.mark = ","), 100 * AREA_ERR_OK,
              100 * AREA_ERR_BAD, format(DIST_TOL_M, big.mark = ",")))
  cat(sprintf("          no area and distance > %s m is dropped; matches farther than %s m are not listed\n",
              format(DIST_TOL_M, big.mark = ","), format(PRINT_MAX_DIST_M, big.mark = ",")))
  cat(strrep("=", 80), "\n")

  start_time <- proc.time()

  # paths
  river_shp_base <- "/data2/share/elpt_2026_001263/YJR/eu_monthly/eu_monthly_lev03_basin/"
  input_prep_dir <- "/data2/share/elpt_2026_001263/YJR/eu_monthly/eu_monthly_lev03_prep"

  # Load station drainage areas from the basin_area column of the observation file.
  obs_file <- "/data2/share/elpt_2026_001263/YJR/eu_monthly/eu_obs_monthly_combined.feather"
  # obs_file <- "/data2/share/elpt_2026_001263/YJR/eu_monthly/eu_obs_monthly.feather"

  # Load the observations (global, read once)
  cat("loading observations...\n")
  obs_data <- as.data.table(read_feather(obs_file))
  # monthly data: date is "YYYY-MM" (for example 1982-01); expand it to "YYYY-MM-01"
  obs_data[, date := paste0(date, "-01")]
  obs_data <- obs_data[value >= 0]
  cat(sprintf("  valid observations: %s rows, %s stations\n",
              format(nrow(obs_data), big.mark = ","),
              format(uniqueN(obs_data$id), big.mark = ",")))
  cat(sprintf("  columns: %s\n", paste(names(obs_data), collapse = ", ")))

  if (!OBS_AREA_COL %in% names(obs_data)) {
    cat(sprintf("  [!] the observation table has no %s column, the area rules will treat every match as having no area!\n", OBS_AREA_COL))
    cat("      to filter by area, use a feather with basin_area (for example eu_obs_monthly_combined.feather)\n")
  } else {
    cat(sprintf("  station area: %s of %s stations are non-missing\n",
                format(uniqueN(obs_data$id), big.mark = ","),
                format(uniqueN(obs_data[!is.na(get(OBS_AREA_COL)), id]), big.mark = ",")))
  }

  # Build the global station sf object (done once)
  cat("building station geometries...\n")
  keep_cols <- intersect(c("id", "latitude", "longitude", OBS_AREA_COL), names(obs_data))
  unique_stations <- unique(obs_data[, ..keep_cols])
  # if the same (id, longitude, latitude) appears with and without an area, keep the row with the area
  if (OBS_AREA_COL %in% names(unique_stations)) {
    unique_stations[, .area_na := is.na(get(OBS_AREA_COL))]
    setorder(unique_stations, .area_na)
    unique_stations[, .area_na := NULL]
    unique_stations <- unique(unique_stations, by = c("id", "longitude", "latitude"))
  }
  station_sf <- st_as_sf(unique_stations,
                         coords = c("longitude", "latitude"),
                         crs = 4326)

  # cache the coordinates for the bbox prefilter
  coords_mat <- st_coordinates(station_sf)
  station_coords_dt <- data.table(X = coords_mat[, 1], Y = coords_mat[, 2])
  cat(sprintf("  unique stations: %s\n", format(nrow(station_sf), big.mark = ",")))

  # Scan the basins (folders are named by basin id)
  cat("scanning basin folders...\n")
  folders <- list.dirs(input_prep_dir, full.names = FALSE, recursive = FALSE)
  folders   <- folders[grepl("^[0-9]+$", folders)]   # exclude .done/.locks/tmp_extract and similar
  basin_ids <- sort(folders)
  n_basins  <- length(basin_ids)
  cat(sprintf("  %d basins found\n", n_basins))
  cat(strrep("=", 80), "\n")

  # Process basin by basin
  processed_count <- 0
  total_records   <- 0
  total_drop      <- 0
  total_bad       <- 0
  total_no_st_area <- 0
  total_no_rv_area <- 0

  for (idx in seq_along(basin_ids)) {
    res <- tryCatch(
      process_one_basin(
        basin_id          = basin_ids[idx],
        idx               = idx,
        n_basins          = n_basins,
        river_shp_base    = river_shp_base,
        input_prep_dir    = input_prep_dir,
        obs_data          = obs_data,
        station_sf        = station_sf,
        station_coords_dt = station_coords_dt
      ),
      error = function(e) {
        cat(sprintf("[%d/%d] %s: failed - %s\n",
                    idx, n_basins, basin_ids[idx], e$message))
        list(ok = FALSE, n_match = 0, n_rec = 0, n_drop = 0L, n_bad = 0L,
             n_no_station_area = 0L, n_no_reach_area = 0L)
      }
    )

    total_drop       <- total_drop + res$n_drop
    total_bad        <- total_bad + res$n_bad
    total_no_st_area <- total_no_st_area + res$n_no_station_area
    total_no_rv_area <- total_no_rv_area + res$n_no_reach_area

    if (isTRUE(res$ok)) {
      processed_count <- processed_count + 1
      total_records   <- total_records + res$n_rec
    }
  }

  # Summary
  total_time <- (proc.time() - start_time)["elapsed"]
  cat("\n", strrep("=", 80), "\n")
  cat("processing complete!\n")
  cat(sprintf("succeeded: %d/%d basins\n", processed_count, n_basins))
  cat(sprintf("the area rules dropped %s station to segment matches in total:\n", format(total_drop, big.mark = ",")))
  cat(sprintf("    area error >%.0f%% and distance >%s m : %s\n",
              100 * AREA_ERR_BAD, format(DIST_TOL_M, big.mark = ","),
              format(total_bad, big.mark = ",")))
  cat(sprintf("    no station area and distance >%s m : %s\n",
              format(DIST_TOL_M, big.mark = ","),
              format(total_no_st_area, big.mark = ",")))
  cat(sprintf("    no segment area and distance >%s m : %s\n",
              format(DIST_TOL_M, big.mark = ","),
              format(total_no_rv_area, big.mark = ",")))
  cat(sprintf("total records: %s\n", format(total_records, big.mark = ",")))
  cat(sprintf("total time: %.1fs (%.1f minutes)\n", total_time, total_time / 60))
  cat(sprintf("end time: %s\n", format(Sys.time(), "%Y-%m-%d %H:%M:%S")))
  cat(strrep("=", 80), "\n")
}

main()
