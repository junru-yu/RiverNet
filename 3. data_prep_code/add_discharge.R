# "Add monthly GloFAS discharge by averaging raster values at each river segment's vertices."

library(terra)
library(sf)
library(ncdf4)
library(data.table)
library(arrow)
library(parallel)

# Path configuration
prep_dir      <- "/data2/share/elpt_2026_001263/YJR/eu_monthly/eu_monthly_lev03_prep"
flood_dir     <- "/data2/share/elpt_2026_001263/YJR/eu_monthly/eu_monthly_lev03_basin"
discharge_dir <- "/data2/share/elpt_2026_001263/YJR/eu_monthly/glofas_monthly_nc"

DISC_VAR <- "avg_dis"    # discharge variable name in the nc files (time, latitude, longitude)

# Index the avg_dis layers in each annual NetCDF file by month.
cat("scanning the monthly discharge NC files...\n")
disc_files <- sort(list.files(discharge_dir, pattern = "\\.nc$", full.names = TRUE))
cat(sprintf("  found %d files\n", length(disc_files)))

get_month_dates <- function(nc_file) {
  nc <- nc_open(nc_file); on.exit(nc_close(nc))
  tv <- ncvar_get(nc, "time")
  tu <- ncatt_get(nc, "time", "units")$value
  if (grepl("seconds since", tu)) {
    origin <- as.POSIXct(trimws(sub("seconds since\\s*", "", tu)), tz = "UTC")
    d <- as.Date(origin + as.numeric(tv), tz = "UTC")
  } else if (grepl("hours since", tu)) {
    origin <- as.POSIXct(trimws(sub("hours since\\s*", "", tu)), tz = "UTC")
    d <- as.Date(origin + as.numeric(tv) * 3600, tz = "UTC")
  } else if (grepl("days since", tu)) {
    origin <- as.Date(as.POSIXct(trimws(sub("days since\\s*", "", tu)), tz = "UTC"))
    d <- origin + as.numeric(tv)
  } else stop(sprintf("cannot parse the time units: %s", tu))
  format(as.Date(d), "%Y-%m-01")
}

disc_date_map <- rbindlist(lapply(disc_files, function(f) {
  d <- tryCatch(get_month_dates(f), error = function(e) {
    cat(sprintf("  !! time parsing failed: %s - %s\n", basename(f), conditionMessage(e))); NULL
  })
  if (is.null(d)) return(NULL)
  data.table(date = d, nc_file = f, layer_idx = seq_along(d))
}))
disc_date_map <- disc_date_map[!duplicated(date, fromLast = TRUE)]
setkey(disc_date_map, date)
cat(sprintf("  discharge month map: %d months (%s to %s)\n\n",
            nrow(disc_date_map), min(disc_date_map$date), max(disc_date_map$date)))

# Helper functions
read_dis_raster <- function(nc_file) {
  r <- tryCatch(terra::rast(nc_file, subds = DISC_VAR), error = function(e) NULL)
  if (is.null(r)) r <- tryCatch(terra::rast(nc_file), error = function(e) NULL)
  if (!is.null(r) && (is.na(terra::crs(r)) || terra::crs(r) == "")) terra::crs(r) <- "EPSG:4326"
  r
}

# Main processing function (adds discharge only)
process_watershed <- function(ws_dir) {
  ws_id        <- basename(ws_dir)                       # folders are named directly by basin id
  parquet_path <- file.path(ws_dir, paste0(ws_id, "_input.parquet"))
  if (!file.exists(parquet_path)) return(NULL)

  seg_df <- as.data.table(read_parquet(parquet_path))

  cat(sprintf("\n%s\n  basin: %s\n%s\n",
              strrep("=", 60), ws_id, strrep("=", 60)))
  t_total <- Sys.time()

  # required columns
  for (need_col in c("seg_id_nat", "date")) {
    if (!(need_col %in% colnames(seg_df))) {
      cat(sprintf("  !! missing required column '%s', skipping\n", need_col))
      return(NULL)
    }
  }
  seg_df[, date       := as.character(as.Date(date))]
  seg_df[, seg_id_nat := as.numeric(seg_id_nat)]
  cat(sprintf("  data rows: %s, columns: %d\n",
              format(nrow(seg_df), big.mark = ","), ncol(seg_df)))

  # Drop the existing discharge column (rebuilt below)
  if ("discharge" %in% colnames(seg_df)) {
    seg_df[, discharge := NULL]
    cat("  dropped the existing discharge column\n")
  }

  months_needed <- sort(unique(seg_df$date))

  # Read the segment geometries
  rivers_shp_path <- file.path(flood_dir, ws_id, "major_rivers.shp")

  if (!file.exists(rivers_shp_path)) {
    cat(sprintf("  !! segment file not found: %s\n     discharge set to 0\n", rivers_shp_path))
    seg_df[, discharge := 0]
  } else {
    rivers <- vect(rivers_shp_path)
    if (is.na(crs(rivers)) || crs(rivers) == "") crs(rivers) <- "EPSG:4326"

    rivers_attr <- data.table(
      seg_id_nat = as.numeric(rivers$HYRIV_ID),
      idx        = seq_len(length(rivers))
    )
    seg_ids_needed <- unique(seg_df$seg_id_nat)
    rivers_attr    <- rivers_attr[seg_id_nat %in% seg_ids_needed]
    rivers_sub     <- rivers[rivers_attr$idx]

    cat(sprintf("  shp segments: %d  parquet needs: %d  matched: %d\n",
                length(rivers), length(seg_ids_needed), length(rivers_attr)))
    rm(rivers); gc()

    if (length(rivers_sub) == 0) {
      cat("  !! no matching segments, discharge set to 0\n")
      seg_df[, discharge := 0]
    } else {

      # Crop extent
      rivers_ext <- ext(rivers_sub)
      buf <- 0.5
      crop_ext <- ext(
        xmin(rivers_ext) - buf, xmax(rivers_ext) + buf,
        ymin(rivers_ext) - buf, ymax(rivers_ext) + buf
      )
      crop_coords <- c(xmin(crop_ext), xmax(crop_ext),
                       ymin(crop_ext), ymax(crop_ext))

      # Segment vertices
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

      # Month matching
      cat("\n  ========== discharge (monthly, mean over segment vertices) ==========\n")
      disc_matched <- merge(data.table(date = months_needed),
                            disc_date_map, by = "date", all.x = TRUE)
      n_missing_d <- sum(is.na(disc_matched$nc_file))
      cat(sprintf("  discharge months matched: %d/%d, missing: %d\n",
                  sum(!is.na(disc_matched$nc_file)), length(months_needed), n_missing_d))
      if (n_missing_d > 0 && n_missing_d <= 12) {
        cat(sprintf("    missing months: %s\n",
                    paste(disc_matched[is.na(nc_file), date], collapse = ", ")))
      }
      disc_matched <- disc_matched[!is.na(nc_file)]

      if (nrow(disc_matched) == 0) {
        seg_df[, discharge := 0]
        cat("  no usable discharge data, discharge set to 0\n")
      } else {
        all_results <- list()

        for (nc_f in unique(disc_matched$nc_file)) {
          file_rows   <- disc_matched[nc_file == nc_f]
          layer_idx   <- file_rows$layer_idx
          layer_dates <- file_rows$date

          cat(sprintf("    [discharge] %s: extracting %d months...\n",
                      basename(nc_f), length(layer_idx)))

          r <- read_dis_raster(nc_f)
          if (is.null(r)) { cat("      !! raster read failed, skipping\n"); next }

          # Read only the part of the grid within the basin extent.
          r <- tryCatch(terra::crop(r, terra::ext(crop_coords)), error = function(e) NULL)
          if (is.null(r) || terra::ncell(r) == 0) { cat("      empty after cropping, skipping\n"); next }

          for (j in seq_along(layer_idx)) {
            r_sub <- r[[layer_idx[j]]]
            vals  <- tryCatch(terra::extract(r_sub, pts_vect), error = function(e) NULL)
            if (is.null(vals)) next

            vertex_dt[, val_tmp := vals[[ncol(vals)]]]
            seg_means <- vertex_dt[!is.na(val_tmp),
                                   .(discharge = mean(val_tmp, na.rm = TRUE)),
                                   by = seg_id_nat]
            if (nrow(seg_means) == 0) { vertex_dt[, val_tmp := NULL]; next }
            seg_means[, date := layer_dates[j]]
            all_results[[length(all_results) + 1]] <- seg_means
            vertex_dt[, val_tmp := NULL]
          }
          rm(r); gc()
        }

        if (length(all_results) > 0) {
          disc_dt <- rbindlist(all_results)
          seg_df  <- merge(seg_df, disc_dt,
                           by = c("seg_id_nat", "date"), all.x = TRUE)
          na_pct <- round(sum(is.na(seg_df$discharge)) / nrow(seg_df) * 100, 1)
          cat(sprintf("    discharge NA share: %s%%\n", na_pct))
          seg_df[is.na(discharge), discharge := 0]
          rm(disc_dt)
        } else {
          seg_df[, discharge := 0]
        }
        rm(all_results); gc()
      }
      rm(vertex_dt, pts_vect); gc()
    }
    rm(rivers_sub); gc()
  }

  # Save (temporary file + rename)
  tmp_path <- paste0(parquet_path, ".tmp")
  write_parquet(seg_df, tmp_path)
  file.rename(tmp_path, parquet_path)

  elapsed <- as.numeric(difftime(Sys.time(), t_total, units = "secs"))
  cat(sprintf("\n  [ok] saved: %s (cols: %d, rows: %s) total time: %.1fs\n",
              basename(parquet_path), ncol(seg_df),
              format(nrow(seg_df), big.mark = ","), elapsed))
  rm(seg_df); gc()
}

# Main loop (folders are named directly by basin id)
ws_dirs <- list.dirs(prep_dir, recursive = FALSE, full.names = TRUE)
ws_dirs <- ws_dirs[grepl("^[0-9]+$", basename(ws_dirs))]

ws_dirs_todo <- c()
for (d in ws_dirs) {
  ws_id <- basename(d)
  fp_pq <- file.path(d, paste0(ws_id, "_input.parquet"))
  if (file.exists(fp_pq)) ws_dirs_todo <- c(ws_dirs_todo, d)
}

cat(sprintf("found %d basin folders, %d of them to process\n\n",
            length(ws_dirs), length(ws_dirs_todo)))

processed <- 0; failed <- 0
for (i in seq_along(ws_dirs_todo)) {
  cat(sprintf("\n>>> overall progress: %d/%d <<<", i, length(ws_dirs_todo)))
  ok <- tryCatch({ process_watershed(ws_dirs_todo[i]); TRUE },
                 error = function(e) {
                   cat(sprintf("\n  !! ERROR: %s\n", conditionMessage(e))); FALSE })
  if (ok) processed <- processed + 1 else failed <- failed + 1
}

cat(sprintf("\n\n========== Discharge (monthly) finished! (ok: %d failed: %d) ==========\n",
            processed, failed))
