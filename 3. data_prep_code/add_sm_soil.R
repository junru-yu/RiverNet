# "Add catchment-average soil properties and monthly soil moisture sampled along river segments."

library(terra)
library(sf)
library(exactextractr)
library(data.table)
library(arrow)
library(parallel)
SM_CORES <- 32L 
# Paths
#    - prep_dir : prepared data directory (eu_monthly_lev03_prep, folders named by basin id)
#    - flood_dir: basin polygon directory (eu_monthly_lev03_basin, holds {id}/major_rivers.shp)
#    - basin_shp_path / GSDE / soil moisture source paths
basin_shp_path <- "/data2/share/elpt_2026_001263/YJR/eu_monthly/basin/basin/hybas_eu_lev12_v1c.shp"
prep_dir       <- "/data2/share/elpt_2026_001263/YJR/eu_monthly/eu_monthly_lev03_prep"
flood_dir      <- "/data2/share/elpt_2026_001263/YJR/eu_monthly/eu_monthly_lev03_basin"

sm_dir         <- "/data2/share/elpt_2026_001263/YJR/factor/sm"              # soil moisture source
gsde_dir       <- "/data2/share/elpt_2026_001263/YJR/factor/GSDE"            # GSDE soil properties

# static soil variables: column name -> file name
soil_static_files <- list(
  AWC_CLASS = "AWC_CLASS1.nc",
  ADD_PROP  = "ADD_PROP1.nc",
  DRAINAGE  = "DRAINAGE1.nc",
  IL        = "IL1.nc",
  NONSOIL   = "NONSOIL1.nc",
  PHASE1    = "PHASE11.nc",
  PHASE2    = "PHASE21.nc",
  REF_DEPTH = "REF_DEPTH1.nc",
  ROOTS     = "ROOTS1.nc",
  SWR       = "SWR1.nc",
  T_TEXTURE = "T_TEXTURE1.nc"
)

# Read the lev12 basin polygons (once, for catchment-mean soil extraction)
cat("Reading lev12 basin polygons (sf)...\n")
basins_all <- sf::st_read(basin_shp_path, quiet = TRUE)
if (is.na(sf::st_crs(basins_all))) sf::st_crs(basins_all) <- 4326
for (col in c("HYBAS_ID", "NEXT_DOWN", "NEXT_SINK", "MAIN_BAS")) {
  if (col %in% names(basins_all)) basins_all[[col]] <- as.numeric(basins_all[[col]])
}
cat(sprintf("  total basins: %d, HYBAS_ID range: %s to %s\n\n",
            nrow(basins_all),
            format(min(basins_all$HYBAS_ID), scientific = FALSE),
            format(max(basins_all$HYBAS_ID), scientific = FALSE)))

# SM date mapping
cat("Scanning SM NetCDF files...\n")
year_dirs <- sort(list.dirs(sm_dir, recursive = FALSE, full.names = TRUE))
sm_files  <- unlist(lapply(year_dirs, function(d) {
  sort(list.files(d, pattern = "\\.nc$", full.names = TRUE))
}))
cat(sprintf("  found %d SM files\n", length(sm_files)))

sm_date_map <- data.table(nc_file = sm_files)
sm_date_map[, date_raw := substr(basename(nc_file), 39, 46)]
sm_date_map[, date := paste0(substr(date_raw, 1, 4), "-",
                              substr(date_raw, 5, 6), "-",
                              substr(date_raw, 7, 8))]
sm_date_map[, date_raw := NULL]
sm_date_map <- sm_date_map[!duplicated(date, fromLast = TRUE)]
setkey(sm_date_map, date)
cat(sprintf("  SM date map: %d days (%s to %s)\n\n",
            nrow(sm_date_map), min(sm_date_map$date), max(sm_date_map$date)))

# Helper functions
# SM helpers
read_sm_raster <- function(f) {
  r <- tryCatch(rast(f, subds = "sm"), error = function(e) NULL)
  if (is.null(r)) r <- tryCatch(rast(f)[[1]], error = function(e2) NULL)
  if (!is.null(r)) {
    if (nlyr(r) > 1) r <- r[[1]]
    if (is.na(crs(r)) || crs(r) == "") crs(r) <- "EPSG:4326"
  }
  r
}

# Soil catchment means
crop_to_basins <- function(r, basins_vect) {
  if (is.na(terra::crs(r)) || terra::crs(r) == "") terra::crs(r) <- "EPSG:4326"
  bv <- basins_vect
  if (!is.na(terra::crs(bv)) && terra::crs(bv) != "" &&
      terra::crs(bv, proj = TRUE) != terra::crs(r, proj = TRUE)) {
    bv <- tryCatch(terra::project(bv, terra::crs(r)), error = function(e) basins_vect)
  }
  tryCatch(terra::crop(r, bv, snap = "out"), error = function(e) r)
}
# Calculate the exact polygon mean for each level 12 basin and soil variable.
extract_soil_basin <- function(nc_path, var_name, basins_sf, basins_vect) {
  if (!file.exists(nc_path)) return(NULL)
  r <- tryCatch(terra::rast(nc_path), error = function(e) NULL)
  if (is.null(r)) return(NULL)
  if (is.na(terra::crs(r)) || terra::crs(r) == "") terra::crs(r) <- "EPSG:4326"
  if (terra::nlyr(r) > 1) r <- r[[1]]
  r <- crop_to_basins(r, basins_vect)
  if (terra::ncell(r) == 0) return(NULL)
  vals <- tryCatch(
    exactextractr::exact_extract(r, basins_sf, fun = "mean", progress = FALSE),
    error = function(e) rep(NA_real_, nrow(basins_sf)))
  dt <- data.table(basin_id = as.numeric(basins_sf$HYBAS_ID), v = as.numeric(vals))
  setnames(dt, "v", var_name)
  dt
}

# Main processing routine
process_watershed <- function(ws_dir) {

  ws_id        <- basename(ws_dir)                       # folder is named directly by basin id
  parquet_path <- file.path(ws_dir, paste0(ws_id, "_input.parquet"))
  if (!file.exists(parquet_path)) return(NULL)

  seg_df <- as.data.table(read_parquet(parquet_path))

  cat(sprintf("\n%s\n  basin: %s\n%s\n",
              strrep("=", 60), ws_id, strrep("=", 60)))
  t_total <- Sys.time()

  # basic checks: soils need basin_id, SM needs seg_id_nat, all need date
  # note: seg_df$date is monthly ("YYYY-MM-01") but the soil moisture sources are
  #       daily, so extract per day, average each month's days, then merge back
  for (need_col in c("seg_id_nat", "basin_id", "date")) {
    if (!(need_col %in% colnames(seg_df))) {
      cat(sprintf("  !! required column '%s' missing, skipping\n", need_col))
      return(NULL)
    }
  }
  seg_df[, date       := as.character(as.Date(date))]
  seg_df[, seg_id_nat := as.numeric(seg_id_nat)]
  seg_df[, basin_id   := as.numeric(basin_id)]
  cat(sprintf("  rows: %s, columns: %d\n",
              format(nrow(seg_df), big.mark = ","), ncol(seg_df)))

  soil_columns <- c(names(soil_static_files), "sm")
  # Skip basins that already contain all soil and soil moisture columns.
  if (all(soil_columns %in% colnames(seg_df))) {
    cat("  [ok] soil and soil moisture columns already present, skipping\n")
    rm(seg_df); gc()
    return("skipped")
  }

  # Remove soil and soil moisture columns before recalculating them.
  cols_rm <- intersect(soil_columns, colnames(seg_df))
  if (length(cols_rm) > 0) {
    seg_df[, (cols_rm) := NULL]
    cat(sprintf("  dropped columns to recompute: %s\n", paste(cols_rm, collapse = ", ")))
  }

  # PART A: static soil variables, catchment (lev12) polygon means
  #         extracted once on the unique basins, then joined back by basin_id
  cat("\n  ========== A. static soil (lev12 catchment means) ==========\n")
  basin_ids <- sort(unique(seg_df$basin_id))
  basin_ids <- basin_ids[!is.na(basin_ids) & basin_ids != 0]
  basins_sub <- basins_all[basins_all$HYBAS_ID %in% basin_ids, ]

  if (nrow(basins_sub) == 0) {
    cat(sprintf("  !! no matching lev12 basins (need %d), all soil variables set to 0\n",
                length(basin_ids)))
    for (vn in names(soil_static_files)) seg_df[, (vn) := 0]
  } else {
    if (is.na(sf::st_crs(basins_sub))) sf::st_crs(basins_sub) <- 4326
    basins_sf   <- basins_sub
    basins_vect <- terra::vect(basins_sf)
    if (is.na(terra::crs(basins_vect)) || terra::crs(basins_vect) == "")
      terra::crs(basins_vect) <- "EPSG:4326"
    cat(sprintf("  unique basins: %d (lev12 polygons matched: %d)\n",
                length(basin_ids), nrow(basins_sf)))

    # accumulate each soil variable in a small table (one row per basin)
    soil_basin <- data.table(basin_id = as.numeric(basins_sf$HYBAS_ID))
    for (vn in names(soil_static_files)) {
      nc_path <- file.path(gsde_dir, soil_static_files[[vn]])
      t0 <- Sys.time()
      sb <- tryCatch(extract_soil_basin(nc_path, vn, basins_sf, basins_vect),
                     error = function(e) NULL)
      if (is.null(sb)) {
        soil_basin[, (vn) := 0]
        cat(sprintf("    [%s] read/extract failed or file missing, set to 0\n", vn))
        next
      }
      soil_basin <- merge(soil_basin, sb, by = "basin_id", all.x = TRUE)
      na_pct <- round(sum(is.na(soil_basin[[vn]])) / nrow(soil_basin) * 100, 1)
      soil_basin[is.na(get(vn)), (vn) := 0]
      cat(sprintf("    [%s] basin missing %.1f%% took %.1fs\n", vn, na_pct,
                  as.numeric(difftime(Sys.time(), t0, units = "secs"))))
      gc()
    }

    # join back to segments in one pass (basin_id is unique, so no row expansion)
    seg_df <- merge(seg_df, soil_basin, by = "basin_id", all.x = TRUE)
    for (vn in names(soil_static_files)) seg_df[is.na(get(vn)), (vn) := 0]
    rm(basins_vect, soil_basin); gc()
  }
  rm(basins_sub); gc()

  # Read river segment geometries for soil moisture sampling.
  rivers_shp_path <- file.path(flood_dir, ws_id, "major_rivers.shp")

  # seg_df$date holds month start days ("YYYY-MM-01"); expand it to every day of
  # those months to match the daily soil moisture files, then collapse to monthly
  months_needed <- sort(unique(seg_df$date))
  month_starts  <- as.Date(months_needed)
  month_ends <- as.Date(vapply(month_starts, function(d) {
    y <- as.integer(format(d, "%Y")); m <- as.integer(format(d, "%m"))
    nx <- if (m == 12) as.Date(sprintf("%d-01-01", y + 1)) else as.Date(sprintf("%d-%02d-01", y, m + 1))
    as.character(nx - 1)
  }, character(1)))
  dates_all <- sort(unique(unlist(lapply(seq_along(month_starts), function(i) {
    as.character(seq(month_starts[i], month_ends[i], by = "day"))
  }))))
  cat(sprintf("  months: %d, expanded to %d days (%s to %s)\n",
              length(months_needed), length(dates_all), min(dates_all), max(dates_all)))

  if (!file.exists(rivers_shp_path)) {
    cat(sprintf("\n  !! segment file not found: %s\n     SM set to 0\n", rivers_shp_path))
    seg_df[, sm := 0]
  } else {
    cat("\n  ========== reading river segment polygons ==========\n")
    rivers <- vect(rivers_shp_path)
    if (is.na(crs(rivers)) || crs(rivers) == "") crs(rivers) <- "EPSG:4326"

    rivers_attr <- data.table(
      seg_id_nat = as.numeric(rivers$HYRIV_ID),
      idx        = seq_len(length(rivers))
    )
    seg_ids_needed <- unique(seg_df$seg_id_nat)
    rivers_attr    <- rivers_attr[seg_id_nat %in% seg_ids_needed]
    rivers_sub     <- rivers[rivers_attr$idx]
    seg_ids_vec    <- rivers_attr$seg_id_nat

    cat(sprintf("  segments in shp: %d  needed by parquet: %d  matched: %d\n",
                length(rivers), length(seg_ids_needed), length(seg_ids_vec)))
    rm(rivers); gc()

    if (length(seg_ids_vec) == 0) {
      cat("  !! no segments matched, SM set to 0\n")
      seg_df[, sm := 0]
    } else {

      # crop extent for the basin
      rivers_ext <- ext(rivers_sub)
      buf <- 0.5
      crop_ext <- ext(
        xmin(rivers_ext) - buf, xmax(rivers_ext) + buf,
        ymin(rivers_ext) - buf, ymax(rivers_ext) + buf
      )
      crop_coords <- c(xmin(crop_ext), xmax(crop_ext),
                       ymin(crop_ext), ymax(crop_ext))

      # Build segment vertex coordinates for soil moisture sampling:
      # split each segment line into its lon/lat vertices, then sample the rasters
      # at those vertices with terra::extract and average by seg_id_nat
      cat("\n  ========== building segment vertices ==========\n")
      rivers_sf  <- sf::st_as_sf(rivers_sub)
      coords_mat <- sf::st_coordinates(rivers_sf)
      feat_col   <- colnames(coords_mat)[ncol(coords_mat)]
      feat_idx   <- as.integer(coords_mat[, feat_col])
      vertex_dt  <- data.table(
        lon        = coords_mat[, "X"],
        lat        = coords_mat[, "Y"],
        seg_id_nat = as.numeric(rivers_sf$HYRIV_ID[feat_idx])
      )
      cat(sprintf("  total vertices: %s\n", format(nrow(vertex_dt), big.mark = ",")))
      pts_vect <- vect(vertex_dt[, .(lon, lat)],
                       geom = c("lon", "lat"), crs = "EPSG:4326")
      rm(rivers_sf, coords_mat)

      # PART B: SM (mean raster value at segment vertices, daily), parallel
      cat("\n  ========== B. SM (segment vertex raster mean, parallel) ==========\n")
      t_sm0 <- Sys.time()

      sm_matched <- merge(data.table(date = dates_all),
                          sm_date_map, by = "date", all.x = TRUE)
      cat(sprintf("  SM dates matched: %d/%d, missing: %d\n",
                  sum(!is.na(sm_matched$nc_file)), length(dates_all),
                  sum(is.na(sm_matched$nc_file))))
      sm_matched <- sm_matched[!is.na(nc_file)]

      if (nrow(sm_matched) == 0) {
        seg_df[, sm := 0]
        cat("  no usable SM data, sm set to 0\n")
      } else {

        # Per-file worker: sample the raster directly at the vertices
        worker_sm <- function(k) {
          f <- sm_matched$nc_file[k]
          d <- sm_matched$date[k]
          r <- read_sm_raster(f)
          if (is.null(r)) return(NULL)
          r <- tryCatch(terra::crop(r, terra::ext(crop_coords)), error = function(e) NULL)
          if (is.null(r)) return(NULL)
          vals <- tryCatch(terra::extract(r, pts_vect), error = function(e) NULL)
          if (is.null(vals)) return(NULL)
          val_col <- vals[[ncol(vals)]]
          dt <- data.table(seg_id_nat = vertex_dt$seg_id_nat, val = as.numeric(val_col))
          dm <- dt[!is.na(val), .(sm = mean(val, na.rm = TRUE)), by = seg_id_nat]
          if (nrow(dm) == 0) return(NULL)
          dm[, date := d]
          dm
        }

        n_cores <- max(1L, min(SM_CORES, parallel::detectCores() - 1L))
        cat(sprintf("  parallel workers: %d, files to process: %d\n", n_cores, nrow(sm_matched)))

        sm_results <- parallel::mclapply(seq_len(nrow(sm_matched)),
                                         worker_sm,
                                         mc.cores = n_cores,
                                         mc.preschedule = TRUE)

        good_list <- sm_results[vapply(sm_results, data.table::is.data.table, logical(1))]
        rm(sm_results); gc()

        if (length(good_list) > 0) {
          sm_dt <- rbindlist(good_list)
          sm_dt[is.na(sm) | is.nan(sm), sm := 0]
          # day to month: map to the month start day, then average by seg_id_nat x month
          sm_dt[, date := format(as.Date(date), "%Y-%m-01")]
          sm_dt <- sm_dt[, .(sm = mean(sm, na.rm = TRUE)), by = .(seg_id_nat, date)]
          seg_df <- merge(seg_df, sm_dt, by = c("seg_id_nat", "date"), all.x = TRUE)
          seg_df[is.na(sm), sm := 0]
          rm(sm_dt)
        } else {
          seg_df[, sm := 0]
        }
        rm(good_list); gc()
      }
      cat(sprintf("  SM time: %.1fs\n",
                  as.numeric(difftime(Sys.time(), t_sm0, units = "secs"))))
      rm(vertex_dt, pts_vect); gc()
    }
    rm(rivers_sub); gc()
  }

  # save (temporary file plus rename)
  tmp_path <- paste0(parquet_path, ".tmp")
  write_parquet(seg_df, tmp_path)
  file.rename(tmp_path, parquet_path)

  elapsed <- as.numeric(difftime(Sys.time(), t_total, units = "secs"))
  cat(sprintf("\n  [ok] saved: %s (cols:%d, rows:%s) total time: %.1fs\n",
              basename(parquet_path), ncol(seg_df),
              format(nrow(seg_df), big.mark = ","), elapsed))
  rm(seg_df); gc()
}

# Process each basin directory.
ws_dirs <- list.dirs(prep_dir, recursive = FALSE, full.names = TRUE)
ws_dirs <- ws_dirs[grepl("^[0-9]+$", basename(ws_dirs))]   # folders are named directly by basin id

ws_dirs_todo <- c()
for (d in ws_dirs) {
  ws_id <- basename(d)
  fp_pq <- file.path(d, paste0(ws_id, "_input.parquet"))
  if (file.exists(fp_pq)) ws_dirs_todo <- c(ws_dirs_todo, d)
}

cat(sprintf("found %d basin folders, %d to process\n\n",
            length(ws_dirs), length(ws_dirs_todo)))

processed <- 0; skipped <- 0; failed <- 0
for (i in seq_along(ws_dirs_todo)) {
  cat(sprintf("\n>>> progress: %d/%d <<<", i, length(ws_dirs_todo)))
  res <- tryCatch(
    process_watershed(ws_dirs_todo[i]),
    error = function(e) {
      cat(sprintf("\n  !! ERROR: %s\n", conditionMessage(e)))
      "error"
    }
  )
  if (identical(res, "skipped")) skipped <- skipped + 1
  else if (identical(res, "error")) failed <- failed + 1
  else processed <- processed + 1
}

cat(sprintf("\n\n========== Soil + SM all done! (new: %d, already done: %d, failed: %d) ==========\n",
            processed, skipped, failed))
