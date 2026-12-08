# "Average monthly ERA5 variables over level 12 catchments and join them to river segment records."

library(terra)
library(sf)
library(exactextractr)
library(parallel)
library(data.table)
library(arrow)

# Paths and variables (Europe, monthly)
basin_shp_path <- "/data2/share/elpt_2026_001263/YJR/eu_monthly/basin/basin/hybas_eu_lev12_v1c.shp"
prep_dir       <- "/data2/share/elpt_2026_001263/YJR/eu_monthly/eu_monthly_lev03_prep"
tmp_dir        <- file.path(prep_dir, "tmp_extract")
dir.create(tmp_dir, showWarnings = FALSE, recursive = TRUE)

# Basin folders are named directly by basin id (for example 2040005130);
# each group input file is already {ws_id}_input.parquet
flood_basin_dir <- "/data2/share/elpt_2026_001263/YJR/eu_monthly/eu_monthly_lev03_basin"

# ERA5 monthly variables
# except ssrd: one tif per year, 12 bands for January through December;
#            the year sits 4 chars before the first underscore (lblk1982_0.1.tif)
era5_root <- "/data2/share/elpt_2026_001263/YJR/eu_monthly/era5_monthly"

era5_yearly_vars <- list(
  pev  = list(dir = file.path(era5_root, "pev"),  fun = "mean"),
  sro  = list(dir = file.path(era5_root, "sro"),  fun = "sum"),
  tp   = list(dir = file.path(era5_root, "tp"),   fun = "sum"),
  ssro = list(dir = file.path(era5_root, "ssro"), fun = "sum"),
  lblk = list(dir = file.path(era5_root, "lblk"), fun = "mean"),
  sd   = list(dir = file.path(era5_root, "sd"),   fun = "mean"),
  stl1 = list(dir = file.path(era5_root, "stl1"), fun = "mean"),
  stl2 = list(dir = file.path(era5_root, "stl2"), fun = "mean"),
  stl3 = list(dir = file.path(era5_root, "stl3"), fun = "mean"),
  stl4 = list(dir = file.path(era5_root, "stl4"), fun = "mean"),
  t2m  = list(dir = file.path(era5_root, "t2m"),  fun = "mean"),
  u10  = list(dir = file.path(era5_root, "u10"),  fun = "mean"),
  v10  = list(dir = file.path(era5_root, "v10"),  fun = "mean")
)

# ssrd: one tif per month, named YYYYMM.tif (for example 198202.tif)
era5_ssrd_dir <- file.path(era5_root, "ssrd")

# Static variables
static_vars <- list(
  dem = "/data2/share/elpt_2026_001263/YJR/factor/dem/hyd_glo_dem_15s.tif",
  gw  = "/data2/share/elpt_2026_001263/YJR/factor/groundwater/globgm-wtd-ss.tif"
)
lai_dir <- "/data2/share/elpt_2026_001263/YJR/factor/GLOBMAPLAI"

n_workers <- 6
# segment panel row cap (n_seg * n_month); above it save only the basin panel, avoiding OOM
SEG_PANEL_ROW_LIMIT <- 2e8

# year range handled by this run
YEAR_START <- 1982L
YEAR_END   <- 2022L

# Read the basin polygons (sf, keeping HYBAS_ID numeric)
cat("Reading basin polygons (sf)...\n")
basins_all <- sf::st_read(basin_shp_path, quiet = TRUE)
if (is.na(sf::st_crs(basins_all))) sf::st_crs(basins_all) <- 4326
for (col in c("HYBAS_ID", "NEXT_DOWN", "NEXT_SINK", "MAIN_BAS")) {
  if (col %in% names(basins_all)) basins_all[[col]] <- as.numeric(basins_all[[col]])
}
cat(sprintf("  total basins: %d, HYBAS_ID range: %s to %s\n\n",
            nrow(basins_all),
            format(min(basins_all$HYBAS_ID), scientific = FALSE),
            format(max(basins_all$HYBAS_ID), scientific = FALSE)))

# Extraction helpers (crop only, never mask; exact_extract clips by polygon)
#    all return basin_id x date (monthly); nothing is extracted at segment level
crop_to_basins <- function(r, basins_vect) {
  if (is.na(terra::crs(r)) || terra::crs(r) == "") terra::crs(r) <- "EPSG:4326"
  bv <- basins_vect
  if (!is.na(terra::crs(bv)) && terra::crs(bv) != "" &&
      terra::crs(bv, proj = TRUE) != terra::crs(r, proj = TRUE)) {
    bv <- tryCatch(terra::project(bv, terra::crs(r)), error = function(e) basins_vect)
  }
  tryCatch(terra::crop(r, bv, snap = "out"), error = function(e) r)
}

# find the file for a year using the "4 chars before the first underscore" rule
find_year_tif <- function(var_dir, yr) {
  files <- list.files(var_dir, pattern = "\\.tif$", full.names = TRUE, ignore.case = TRUE)
  if (length(files) == 0) return(NA_character_)
  fname <- basename(files)
  upos  <- regexpr("_", fname, fixed = TRUE)
  ok    <- upos > 4
  yrs   <- rep(NA_integer_, length(fname))
  if (any(ok)) {
    yrs[ok] <- suppressWarnings(as.integer(substr(fname[ok], upos[ok] - 4, upos[ok] - 1)))
  }
  hit <- which(yrs == yr)
  if (length(hit) == 0) return(NA_character_)
  files[hit[1]]
}

# extract a monthly variable stored as one tif per year (12 bands, Jan to Dec)
extract_year_tif_monthly <- function(yr, var_dir, var_name, basins_sf, basins_vect, agg_fun) {
  tif_path <- find_year_tif(var_dir, yr)
  if (is.na(tif_path)) return(NULL)
  r <- terra::rast(tif_path)
  if (is.na(terra::crs(r)) || terra::crs(r) == "") terra::crs(r) <- "EPSG:4326"
  n_bands  <- terra::nlyr(r)
  n_months <- min(12L, n_bands)
  if (n_bands > n_months) r <- r[[1:n_months]]
  month_dates <- sprintf("%d-%02d-01", yr, 1:n_months)

  r <- crop_to_basins(r, basins_vect)
  if (terra::ncell(r) == 0) return(NULL)

  extracted <- tryCatch(
    exactextractr::exact_extract(r, basins_sf, fun = agg_fun, progress = FALSE),
    error = function(e) NULL)
  if (is.null(extracted)) return(NULL)

  mat <- as.matrix(extracted)
  n_basins <- nrow(basins_sf)
  dt <- data.table(
    basin_id = rep(basins_sf$HYBAS_ID, times = n_months),
    date     = rep(month_dates, each = n_basins),
    val      = as.vector(mat)
  )
  setnames(dt, "val", var_name)
  dt
}

# ssrd: one tif per month (YYYYMM.tif); one task covers all 12 months of a year
extract_ssrd_year <- function(yr, var_dir, var_name, basins_sf, basins_vect) {
  out <- vector("list", 12L)
  for (mon in 1:12) {
    tif_path <- file.path(var_dir, sprintf("%d%02d.tif", yr, mon))
    if (!file.exists(tif_path)) next
    r <- terra::rast(tif_path)
    if (is.na(terra::crs(r)) || terra::crs(r) == "") terra::crs(r) <- "EPSG:4326"
    if (terra::nlyr(r) > 1) r <- r[[1]]
    r <- crop_to_basins(r, basins_vect)
    if (terra::ncell(r) == 0) next

    vals <- tryCatch(
      exactextractr::exact_extract(r, basins_sf, fun = "mean", progress = FALSE),
      error = function(e) NULL)
    if (is.null(vals)) next

    out[[mon]] <- data.table(
      basin_id = basins_sf$HYBAS_ID,
      date     = sprintf("%d-%02d-01", yr, mon),
      val      = vals
    )
  }
  res <- rbindlist(out)
  if (nrow(res) == 0) return(NULL)
  setnames(res, "val", var_name)
  res[]
}

extract_static_var <- function(tif_path, var_name, basins_sf, basins_vect) {
  if (!file.exists(tif_path)) { cat(sprintf("file not found: %s, ", tif_path)); return(NULL) }
  r <- terra::rast(tif_path)
  if (is.na(terra::crs(r)) || terra::crs(r) == "") terra::crs(r) <- "EPSG:4326"
  if (terra::nlyr(r) > 1) r <- r[[1]]
  r <- crop_to_basins(r, basins_vect)
  if (terra::ncell(r) == 0) return(NULL)
  vals <- tryCatch(
    exactextractr::exact_extract(r, basins_sf, fun = "mean", progress = FALSE),
    error = function(e) rep(NA_real_, nrow(basins_sf)))
  dt <- data.table(basin_id = basins_sf$HYBAS_ID, val = vals)
  setnames(dt, "val", var_name)
  dt
}

# LAI: monthly (mean of the LAI composite periods overlapping the month)
build_lai_lookup <- function(years_needed) {
  all_files <- list.files(lai_dir,
                          pattern = "GlobMapLAIV3\\.A\\d{7}.*\\.tif$",
                          full.names = TRUE)
  if (length(all_files) == 0) { cat("no LAI files found! "); return(NULL) }
  fnames <- basename(all_files)
  m <- regmatches(fnames, regexec("A(\\d{4})(\\d{3})", fnames))
  lai_dt <- data.table(
    file = all_files,
    year = sapply(m, function(x) as.integer(x[2])),
    doy  = sapply(m, function(x) as.integer(x[3]))
  )
  lai_dt[, start_date := as.Date(paste0(year, "-01-01")) + doy - 1]
  min_yr <- min(years_needed) - 1; max_yr <- max(years_needed)
  lai_dt <- lai_dt[year >= min_yr & year <= max_yr]
  lai_dt <- lai_dt[order(start_date)]
  lai_dt[, end_date := shift(start_date, type = "lead") - 1]
  lai_dt[is.na(end_date), end_date := as.Date(paste0(max_yr, "-12-31"))]
  lai_dt
}

# for each month, extract every overlapping LAI composite file and average per basin_id x month
extract_lai_monthly <- function(years_needed, month_starts, month_ends,
                                basins_sf, rebuild_mask, n_workers) {
  lai_info <- build_lai_lookup(years_needed)
  if (is.null(lai_info) || nrow(lai_info) == 0) return(NULL)

  months_dt <- data.table(month_idx = seq_along(month_starts),
                          m_start = month_starts, m_end = month_ends)
  setkey(months_dt, m_start, m_end)

  li <- copy(lai_info)
  setnames(li, c("start_date", "end_date"), c("p_start", "p_end"))
  setkey(li, p_start, p_end)

  ov <- foverlaps(li, months_dt,
                  by.x = c("p_start", "p_end"), by.y = c("m_start", "m_end"),
                  type = "any", nomatch = NULL)
  if (nrow(ov) == 0) return(NULL)

  file_groups <- split(ov$month_idx, ov$file)
  task_files  <- names(file_groups)

  worker_results <- mclapply(task_files, function(f) {
    tryCatch({
      bv <- rebuild_mask()
      r <- terra::rast(f)
      if (is.na(terra::crs(r)) || terra::crs(r) == "") terra::crs(r) <- "EPSG:4326"
      if (terra::nlyr(r) > 1) r <- r[[1]]
      r <- crop_to_basins(r, bv)
      if (terra::ncell(r) == 0) return(NULL)
      vals <- tryCatch(
        exactextractr::exact_extract(r, basins_sf, fun = "mean", progress = FALSE),
        error = function(e) NULL)
      if (is.null(vals)) return(NULL)
      list(basin_id = basins_sf$HYBAS_ID, val = vals, midx = file_groups[[f]])
    }, error = function(e) NULL)
  }, mc.cores = min(n_workers, length(task_files)))

  valid <- sapply(worker_results, function(x) is.list(x) && !is.null(x$val))
  if (!any(valid)) return(NULL)
  worker_results <- worker_results[valid]

  expanded <- rbindlist(lapply(worker_results, function(x) {
    n_basins <- length(x$basin_id)
    data.table(
      basin_id  = rep(x$basin_id, times = length(x$midx)),
      month_idx = rep(x$midx, each = n_basins),
      val       = rep(x$val, times = length(x$midx))
    )
  }))

  lai_monthly <- expanded[, .(lai = mean(val, na.rm = TRUE)), by = .(basin_id, month_idx)]
  lai_monthly[, date := format(month_starts[month_idx], "%Y-%m-01")]
  lai_monthly[, month_idx := NULL]
  lai_monthly[]
}

# Main processing routine
process_watershed <- function(ws_dir) {
  ws_id <- basename(ws_dir)                       # folder is named directly by basin id
  parquet_path <- file.path(ws_dir, paste0(ws_id, "_input.parquet"))

  if (!file.exists(parquet_path)) return(NULL)
  seg_df <- as.data.table(read_parquet(parquet_path))

  cat(sprintf("\n%s\nbasin: %s\n%s\n", strrep("=", 60), ws_id, strrep("=", 60)))
  t_total <- Sys.time()

  if (!"basin_id" %in% names(seg_df)) { cat("  basin_id column missing, skipping\n"); return(NULL) }
  seg_df[, basin_id := as.numeric(basin_id)]
  seg_df <- seg_df[!is.na(basin_id) & basin_id != 0]

  all_var_names <- c(names(era5_yearly_vars), "ssrd", names(static_vars), "lai")

  # <<< drop date plus every climate column to recover the genuinely unique
  #     segments (seg_id_nat), so an already expanded panel is never expanded again
  drop_cols <- intersect(c("date", all_var_names), names(seg_df))
  if (length(drop_cols)) seg_df[, (drop_cols) := NULL]
  seg_static <- unique(seg_df)
  rm(seg_df)

  n_seg <- nrow(seg_static)
  basin_ids <- sort(unique(seg_static$basin_id))
  if (length(basin_ids) == 0) { cat("  no valid basin_id, skipping\n"); return(NULL) }
  cat(sprintf("  unique segments: %d, unique lev12 basins: %d\n", n_seg, length(basin_ids)))

  basins_sub <- basins_all[basins_all$HYBAS_ID %in% basin_ids, ]
  cat(sprintf("  matched basins: %d, years: %d to %d (monthly)\n",
              nrow(basins_sub), YEAR_START, YEAR_END))
  if (nrow(basins_sub) == 0) { cat("  no matching basins, skipping\n"); return(NULL) }
  if (is.na(sf::st_crs(basins_sub))) sf::st_crs(basins_sub) <- 4326
  basins_sf <- basins_sub

  # <<< first crop with the whole-basin outline (eu_monthly_lev03_basin/{ws_id}/basin.shp),
  #     which shrinks the raster extent; exact_extract still returns the area-weighted
  #     mean per lev12 sub-basin on basins_sf.
  #     The mask is read from disk once, cached in memory as sf, and rebuilt from
  #     memory after a fork, so no worker task re-reads the disk
  flood_basin_shp <- file.path(flood_basin_dir, as.character(ws_id), "basin.shp")
  mask_sf <- NULL
  if (file.exists(flood_basin_shp)) {
    mask_sf <- tryCatch(sf::st_read(flood_basin_shp, quiet = TRUE), error = function(e) NULL)
    if (!is.null(mask_sf) && is.na(sf::st_crs(mask_sf))) sf::st_crs(mask_sf) <- 4326
  }
  if (!is.null(mask_sf) && nrow(mask_sf) > 0) {
    cat(sprintf("  [ok] using the flood basin outline for cropping (cached): %s\n", flood_basin_shp))
  } else {
    cat(sprintf("  [warn] flood basin outline missing or unreadable, falling back to lev12 sub-basins\n"))
    mask_sf <- basins_sf
  }
  rebuild_mask <- function() {
    mv <- terra::vect(mask_sf)
    if (is.na(terra::crs(mv)) || terra::crs(mv) == "") terra::crs(mv) <- "EPSG:4326"
    mv
  }

  # Monthly date sequence
  full_months <- seq(as.Date(sprintf("%d-01-01", YEAR_START)),
                     as.Date(sprintf("%d-12-01", YEAR_END)), by = "month")
  month_starts <- full_months
  month_ends   <- c(full_months[-1] - 1, as.Date(sprintf("%d-12-31", YEAR_END)))
  n_month    <- length(full_months)
  date_chars <- format(full_months, "%Y-%m-01")
  years_needed <- YEAR_START:YEAR_END

  # <<< core: extract and merge only on the small basin_id x date (monthly) panel
  basin_panel <- CJ(basin_id = basin_ids, date = date_chars)
  setkey(basin_panel, basin_id, date)

  # A. ERA5 monthly variables (one tif per year, 12 bands, by year)
  for (vn in names(era5_yearly_vars)) {
    vd <- era5_yearly_vars[[vn]]$dir
    vf <- era5_yearly_vars[[vn]]$fun
    t0 <- Sys.time()
    res_list <- mclapply(as.list(years_needed), function(yr) {
      tryCatch({
        bv <- rebuild_mask()
        extract_year_tif_monthly(yr, vd, vn, basins_sf, bv, vf)
      }, error = function(e) NULL)
    }, mc.cores = min(n_workers, length(years_needed)))

    valid   <- sapply(res_list, is.data.table)
    vals_dt <- if (any(valid)) rbindlist(res_list[valid]) else data.table()
    if (nrow(vals_dt) > 0) {
      basin_panel <- merge(basin_panel, vals_dt, by = c("basin_id", "date"), all.x = TRUE)
      nan_pct <- round(sum(is.na(basin_panel[[vn]])) / nrow(basin_panel) * 100, 1)
    } else { basin_panel[, (vn) := NA_real_]; nan_pct <- 100 }
    cat(sprintf("  [%s] monthly/%s missing %.1f%% took %.1fs\n", vn, vf, nan_pct,
                as.numeric(difftime(Sys.time(), t0, units = "secs"))))
    rm(res_list, vals_dt); gc()
  }

  # B. ssrd (one tif per month, parallel by year)
  {
    vn <- "ssrd"; t0 <- Sys.time()
    res_list <- mclapply(as.list(years_needed), function(yr) {
      tryCatch({
        bv <- rebuild_mask()
        extract_ssrd_year(yr, era5_ssrd_dir, vn, basins_sf, bv)
      }, error = function(e) NULL)
    }, mc.cores = min(n_workers, length(years_needed)))

    valid   <- sapply(res_list, is.data.table)
    vals_dt <- if (any(valid)) rbindlist(res_list[valid]) else data.table()
    if (nrow(vals_dt) > 0) {
      basin_panel <- merge(basin_panel, vals_dt, by = c("basin_id", "date"), all.x = TRUE)
      nan_pct <- round(sum(is.na(basin_panel[[vn]])) / nrow(basin_panel) * 100, 1)
    } else { basin_panel[, (vn) := NA_real_]; nan_pct <- 100 }
    cat(sprintf("  [%s] monthly/mean missing %.1f%% took %.1fs\n", vn, nan_pct,
                as.numeric(difftime(Sys.time(), t0, units = "secs"))))
    rm(res_list, vals_dt); gc()
  }

  # C. static variables
  basins_vect_main <- rebuild_mask()
  for (vn in names(static_vars)) {
    tp <- static_vars[[vn]]; t0 <- Sys.time()
    static_dt <- tryCatch(
      extract_static_var(tp, vn, basins_sf, basins_vect_main),
      error = function(e) { cat(sprintf("  [%s] error: %s\n", vn, e$message)); NULL })
    if (!is.null(static_dt) && nrow(static_dt) > 0) {
      basin_panel <- merge(basin_panel, static_dt, by = "basin_id", all.x = TRUE)
      nan_pct <- round(sum(is.na(basin_panel[[vn]])) / nrow(basin_panel) * 100, 1)
    } else { basin_panel[, (vn) := NA_real_]; nan_pct <- 100 }
    cat(sprintf("  [%s] static/mean missing %.1f%% took %.1fs\n", vn, nan_pct,
                as.numeric(difftime(Sys.time(), t0, units = "secs"))))
    rm(static_dt)
  }
  rm(basins_vect_main); gc()

  # D. LAI (monthly: mean of composite periods overlapping the month)
  t0 <- Sys.time()
  lai_dt <- tryCatch(
    extract_lai_monthly(years_needed, month_starts, month_ends,
                        basins_sf, rebuild_mask, n_workers),
    error = function(e) { cat(sprintf("  [lai] error: %s\n", e$message)); NULL })
  if (!is.null(lai_dt) && nrow(lai_dt) > 0) {
    basin_panel <- merge(basin_panel, lai_dt, by = c("basin_id", "date"), all.x = TRUE)
    nan_pct <- round(sum(is.na(basin_panel[["lai"]])) / nrow(basin_panel) * 100, 1)
  } else { basin_panel[, lai := NA_real_]; nan_pct <- 100 }
  cat(sprintf("  [lai] composite/mean (average of periods in the month) missing %.1f%% took %.1fs\n",
              nan_pct, as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  rm(lai_dt); gc()

  # join the basin panel back onto segments in one pass (memory cap guard)
  est_rows <- as.numeric(n_seg) * as.numeric(n_month)
  if (est_rows > SEG_PANEL_ROW_LIMIT) {
    out_path <- file.path(ws_dir, paste0(ws_id, "_basin_panel.parquet"))
    tmp_path <- paste0(out_path, ".tmp.", Sys.getpid())
    write_parquet(basin_panel, tmp_path); file.rename(tmp_path, out_path)
    cat(sprintf("  [warn] segment panel would need %.3g rows, over the cap (%.3g), saving only the basin panel: %s\n",
                est_rows, SEG_PANEL_ROW_LIMIT, basename(out_path)))
    cat(sprintf("    (downstream can join back to %d segments by basin_id)\n", n_seg))
    elapsed_total <- as.numeric(difftime(Sys.time(), t_total, units = "secs"))
    cat(sprintf("  [ok] total time: %.1fs\n", elapsed_total))
    rm(basin_panel, seg_static, basins_sub, basins_sf); gc()
    return(invisible(TRUE))
  }

  setkey(seg_static, basin_id)
  seg_panel <- seg_static[basin_panel, on = "basin_id", allow.cartesian = TRUE]
  rm(basin_panel); gc()

  out_path <- file.path(ws_dir, paste0(ws_id, "_input.parquet"))
  tmp_path <- paste0(out_path, ".tmp.", Sys.getpid())
  write_parquet(seg_panel, tmp_path)
  file.rename(tmp_path, out_path)

  elapsed_total <- as.numeric(difftime(Sys.time(), t_total, units = "secs"))
  cat(sprintf("  [ok] saved: %s (cols:%d, rows:%s) total time: %.1fs\n",
              basename(out_path), ncol(seg_panel),
              format(nrow(seg_panel), big.mark = ","), elapsed_total))

  rm(seg_panel, seg_static, basins_sub, basins_sf); gc()
  invisible(TRUE)
}

# Multi-node parallel main loop
args <- commandArgs(trailingOnly = TRUE)
if (length(args) >= 1) n_workers <- as.integer(args[1])
stale_hours <- if (length(args) >= 2) as.numeric(args[2]) else 12

node_name <- as.character(Sys.info()["nodename"]); pid <- Sys.getpid()
cat(sprintf("==== node: %s | PID: %d | internal workers: %d | stale=%.1fh ====\n",
            node_name, pid, n_workers, stale_hours))

lock_root <- file.path(prep_dir, ".locks")
done_root <- file.path(prep_dir, ".done")
dir.create(lock_root, showWarnings = FALSE, recursive = TRUE)
dir.create(done_root, showWarnings = FALSE, recursive = TRUE)

try_claim <- function(ws_dir) {
  ws_id <- basename(ws_dir)
  done_marker <- file.path(done_root, ws_id); lock_dir <- file.path(lock_root, ws_id)
  if (file.exists(done_marker)) return(FALSE)
  if (dir.exists(lock_dir)) {
    age_h <- as.numeric(difftime(Sys.time(), file.info(lock_dir)$mtime, units = "hours"))
    if (is.na(age_h) || age_h < stale_hours) return(FALSE)
    unlink(lock_dir, recursive = TRUE, force = TRUE)
  }
  ok <- suppressWarnings(dir.create(lock_dir))
  if (isTRUE(ok)) writeLines(c(node_name, as.character(pid), as.character(Sys.time())),
                             file.path(lock_dir, "owner.txt"))
  isTRUE(ok)
}
touch_lock <- function(ws_dir) {
  lock_dir <- file.path(lock_root, basename(ws_dir))
  if (dir.exists(lock_dir)) Sys.setFileTime(lock_dir, Sys.time())
}
mark_done <- function(ws_dir) {
  ws_id <- basename(ws_dir)
  file.create(file.path(done_root, ws_id))
  unlink(file.path(lock_root, ws_id), recursive = TRUE, force = TRUE)
}
release_lock <- function(ws_dir) {
  unlink(file.path(lock_root, basename(ws_dir)),
         recursive = TRUE, force = TRUE)
}

ws_dirs <- list.dirs(prep_dir, recursive = FALSE, full.names = TRUE)
ws_dirs <- ws_dirs[grepl("^[0-9]+$", basename(ws_dirs))]   # named by basin id; excludes .locks/.done/tmp_extract

ws_dirs_todo <- c()
for (d in ws_dirs) {
  ws_id <- basename(d)
  fp_pq <- file.path(d, paste0(ws_id, "_input.parquet"))
  if (!file.exists(fp_pq)) next
  if (file.exists(file.path(done_root, ws_id))) next
  ws_dirs_todo <- c(ws_dirs_todo, d)
}

set.seed(as.integer(Sys.time()) %% .Machine$integer.max + pid)
ws_dirs_todo <- sample(ws_dirs_todo)
cat(sprintf("basins: %d, candidates on this node: %d\n\n", length(ws_dirs), length(ws_dirs_todo)))

processed <- 0; skipped <- 0; failed <- 0
for (i in seq_along(ws_dirs_todo)) {
  d <- ws_dirs_todo[i]
  if (!try_claim(d)) { skipped <- skipped + 1; next }
  cat(sprintf("\n>>> [%s] %d/%d (node ok=%d skip=%d fail=%d) <<<",
              node_name, i, length(ws_dirs_todo), processed, skipped, failed))
  touch_lock(d)
  ok <- tryCatch({ process_watershed(d); TRUE },
                 error = function(e) {
                   cat(sprintf("\n  !! ERROR (%s): %s\n", basename(d), conditionMessage(e)))
                   FALSE })
  if (ok) { mark_done(d); processed <- processed + 1 }
  else    { release_lock(d); failed <- failed + 1 }
}
cat(sprintf("\n\n========== [%s] done! processed:%d skipped:%d failed:%d ==========\n",
            node_name, processed, skipped, failed))
