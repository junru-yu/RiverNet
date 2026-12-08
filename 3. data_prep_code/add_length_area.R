# "Add river segment lengths and level 12 catchment areas to the basin Parquet files."

library(sf)
library(data.table)
library(arrow)

# Path configuration
prep_dir       <- "/data2/share/elpt_2026_001263/YJR/eu_monthly/eu_monthly_prep"
flood_dir      <- "/data2/share/elpt_2026_001263/YJR/eu_flood"
basin_shp_path <- "/data2/share/elpt_2026_001263/YJR/eu_monthly/basin/basin/hybas_eu_lev12_v1c.shp"

# The two static variables to add
NEW_COLS <- c("seg_length", "basin_area")

# Read the main basin layer once and build the HYBAS_ID -> SUB_AREA lookup
#     (basin_area maps one-to-one to basin_id globally, so no per-basin read)
cat("Reading main basin vector file, extracting SUB_AREA...\n")
basins_all <- sf::st_read(basin_shp_path, quiet = TRUE)
if (!all(c("HYBAS_ID", "SUB_AREA") %in% names(basins_all))) {
  stop("hybas_eu_lev12_v1c.shp is missing the HYBAS_ID or SUB_AREA field")
}
basin_area_lookup <- as.data.table(sf::st_drop_geometry(basins_all))[
  , .(basin_id = as.numeric(HYBAS_ID), SUB_AREA = as.numeric(SUB_AREA))]
basin_area_lookup <- basin_area_lookup[, .(basin_area = mean(SUB_AREA, na.rm = TRUE)), by = basin_id]
cat(sprintf("  area lookup built for %s basins\n\n", format(nrow(basin_area_lookup), big.mark = ",")))
rm(basins_all); gc()

# Main processing function
#    - seg_length: {flood_dir}/{ws_id}/major_rivers.shp, field LENGTH_KM, joined on HYRIV_ID -> seg_id_nat
#    - basin_area: SUB_AREA field of the main layer hybas_eu_lev12_v1c.shp, joined on HYBAS_ID -> basin_id
#      (basin_area_lookup is read once at the top of the script; here it is a plain lookup)
#    - rows with no matching value get NA
process_watershed <- function(ws_dir) {

  ws_id        <- gsub("eu_|_data", "", basename(ws_dir))
  parquet_path <- file.path(ws_dir, paste0(ws_id, "_input.parquet"))
  if (!file.exists(parquet_path)) return("skipped")

  seg_df <- as.data.table(read_parquet(parquet_path))

  cat(sprintf("\n%s\n  basin group: %s\n%s\n", strrep("=", 60), ws_id, strrep("=", 60)))
  t0 <- Sys.time()

  for (need_col in c("seg_id_nat", "basin_id")) {
    if (!(need_col %in% colnames(seg_df))) {
      cat(sprintf("  !! missing required column '%s', skipping\n", need_col))
      return("skipped")
    }
  }
  seg_df[, seg_id_nat := as.numeric(seg_id_nat)]
  seg_df[, basin_id   := as.numeric(basin_id)]

  # Skip basins that already have both output columns.
  if (all(NEW_COLS %in% colnames(seg_df))) {
    cat("  [done] seg_length/basin_area columns already present, skipping\n")
    rm(seg_df); gc()
    return("skipped")
  }

  # Drop any existing columns and recompute them
  cols_rm <- intersect(NEW_COLS, colnames(seg_df))
  if (length(cols_rm) > 0) {
    seg_df[, (cols_rm) := NULL]
    cat(sprintf("  dropped existing column(s), will recompute: %s\n", paste(cols_rm, collapse = ", ")))
  }

  # A. seg_length (stream length, from LENGTH_KM in major_rivers.shp)
  rivers_shp_path <- file.path(flood_dir, ws_id, "major_rivers.shp")
  seg_len_dt <- NULL
  if (file.exists(rivers_shp_path)) {
    rivers_sf <- tryCatch(sf::st_read(rivers_shp_path, quiet = TRUE), error = function(e) NULL)
    if (!is.null(rivers_sf) && "HYRIV_ID" %in% names(rivers_sf) &&
        "LENGTH_KM" %in% names(rivers_sf)) {
      seg_len_dt <- as.data.table(sf::st_drop_geometry(rivers_sf))[
        , .(seg_id_nat = as.numeric(HYRIV_ID), LENGTH_KM = as.numeric(LENGTH_KM))]
      # Sum lengths across all records for a multipart segment.
      seg_len_dt <- seg_len_dt[, .(seg_length = sum(LENGTH_KM, na.rm = TRUE)), by = seg_id_nat]
    } else {
      cat("  [warn] major_rivers.shp lacks the HYRIV_ID/LENGTH_KM fields\n")
    }
    rm(rivers_sf)
  } else {
    cat(sprintf("  [warn] %s not found\n", rivers_shp_path))
  }

  if (!is.null(seg_len_dt) && nrow(seg_len_dt) > 0) {
    seg_df <- merge(seg_df, seg_len_dt, by = "seg_id_nat", all.x = TRUE)
    na_pct <- round(sum(is.na(seg_df$seg_length)) / nrow(seg_df) * 100, 1)
  } else {
    seg_df[, seg_length := NA_real_]
    na_pct <- 100
  }
  cat(sprintf("  [seg_length] missing %.1f%%\n", na_pct))

  # B. basin_area (catchment area, from SUB_AREA in the main layer hybas_eu_lev12_v1c.shp)
  seg_df <- merge(seg_df, basin_area_lookup, by = "basin_id", all.x = TRUE)
  na_pct <- round(sum(is.na(seg_df$basin_area)) / nrow(seg_df) * 100, 1)
  cat(sprintf("  [basin_area] missing %.1f%%\n", na_pct))

  # Save (temp file + rename, atomic write)
  tmp_path <- paste0(parquet_path, ".tmp")
  write_parquet(seg_df, tmp_path)
  file.rename(tmp_path, parquet_path)

  elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  cat(sprintf("  [done] saved: %s (cols: %d, rows: %s) in %.1fs\n",
              basename(parquet_path), ncol(seg_df),
              format(nrow(seg_df), big.mark = ","), elapsed))

  rm(seg_df); gc()
  "done"
}

# Main loop
ws_dirs <- list.dirs(prep_dir, recursive = FALSE, full.names = TRUE)
ws_dirs <- ws_dirs[grepl("eu_.*_data$", basename(ws_dirs))]

ws_dirs_todo <- c()
for (d in ws_dirs) {
  ws_id  <- gsub("eu_|_data", "", basename(d))
  fp_pq  <- file.path(d, paste0(ws_id, "_input.parquet"))
  if (file.exists(fp_pq)) ws_dirs_todo <- c(ws_dirs_todo, d)
}

cat(sprintf("found %d basin folders, %d to process\n\n",
            length(ws_dirs), length(ws_dirs_todo)))

processed <- 0; skipped <- 0; failed <- 0
for (i in seq_along(ws_dirs_todo)) {
  cat(sprintf("\n>>> overall progress: %d/%d <<<", i, length(ws_dirs_todo)))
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

cat(sprintf("\n\n========== seg_length + basin_area all done! (newly processed: %d, skipped: %d, failed: %d) ==========\n",
            processed, skipped, failed))