# Purpose: Map annual and seasonal mean discharge by river segment.
# Set PARQUET_PATH and the map and output paths. Set FORCE_RECOMPUTE to rebuild the cached means.

suppressPackageStartupMessages({
  library(arrow)      
  library(sf)
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(readr)
  library(grid)
})

options(warn = -1)

PARQUET_PATH <- "E:/dr/riverNet/Q_pred_all_final/csv/pred_all.parquet"
MEANS_CSV        <- "E:/dr/riverNet/Q_pred_all_final/csv/pred_all_seasonal_mean_by_seg.csv"
FORCE_RECOMPUTE  <- FALSE    

BOUNDARY_SHP <- "E:/dr/riverNet/basin/eu_lev03_monthly/eu_lev02_label.shp"
RIVERS_SHP   <- "E:/dr/riverNet/basin/eu_lev03_monthly/eu_lev03_major_rivers.shp"
LABEL_FROM   <- "boundary"
LABEL_SHP    <- "E:/dr/riverNet/basin/eu_lev03_monthly/eu_main_rivers.shp"
LABEL_COL    <- "name"

OUTPUT_DIR <- "E:/dr/riverNet/Q_pred_all_final/plot/annual_analysis/final_maps"

TARGET_CRS <- 3035L

EXTENT_MODE <- "manual"
MAP_LON <- c(-11, 42)     
MAP_LAT <- c(35, 72)      
PAD_DEG <- 0.8            

WIN <- list(lon = MAP_LON, lat = MAP_LAT)

GRATICULE_LON <- seq(-10, 55, by = 20)   
GRATICULE_LAT <- seq(35, 70, by = 10)    

METRICS <- list(
  list(prefix = "discharge", var = "Q_glo",  name = "River discharge (m³ s⁻¹)"),
  list(prefix = "dc_pred",   var = "Q_pred", name = "River discharge (m³ s⁻¹)")
)

PALETTE <- "ylgnbu"       
PALETTES <- list(
  ylgnbu   = c("#ffffd9", "#edf8b1", "#c7e9b4", "#7fcdbb",
               "#41b6c4", "#1d91c0", "#225ea8", "#0c2c84"),
  blues    = c("#f7fbff", "#deebf7", "#c6dbef", "#9ecae1",
               "#6baed6", "#4292c6", "#2171b5", "#08306b"),
  ylorrd   = c("#ffffcc", "#ffeda0", "#fed976", "#feb24c",
               "#fd8d3c", "#fc4e2a", "#e31a1c", "#b10026"),
  viridis8 = c("#440154", "#46327e", "#365c8d", "#277f8e",
               "#1fa187", "#4ac16d", "#a0da39", "#fde725"),
  current  = c("#d73027", "#fc8d59", "#fee090", "#e0f3f8",
               "#91bfdb", "#4575b4", "#313695", "#54278f")
)
BAND_COLORS <- PALETTES[[PALETTE]]

LEGEND_STYLE <- "blocks"

WIDTH_BY_FLOW <- TRUE          
WIDTH_RANGE   <- c(0.3, 1)  
WIDTH_FIXED   <- 0.55          

ANNUAL_BREAKS   <- c(0, 1, 10, 30, 50, 100, 200, 500, 800)     
SEASONAL_BREAKS <- c(0, 1, 10, 30, 50, 200, 500, 800, 1200)    

CLAMP_ABOVE_MAX <- TRUE

ANNUAL_FIG   <- list(width = 14, height = 12, dpi = 400)
SEASONAL_FIG <- list(width = 20, height = 18, dpi = 400)

SHOW_NAME_LABELS <- TRUE             
SHOW_NAME_LABELS_SEASONAL <- FALSE   
NAME_LABEL_SIZE  <- 24      
NAME_LABELS_DROP <- character(0)
NAME_LABEL_ANCHOR <- list()
NAME_LABEL_ROTATE <- TRUE
NAME_LABEL_WRAP   <- FALSE
NAME_LABEL_NUDGE <- list("Volga,Ural" = c(-4, 0, 10),
                         "Mediterranean Sea" = c(-18, 0,-60))
NAME_LABEL_FIRST_ONLY <- FALSE
TEXT_CHAR_W_RATIO <- 0.62   
PANEL_FRAC        <- 0.78   
SEASONAL_FONT_SCALE <- 1.35
NAME_LABEL_EDGE_PAD <- c(x = 0.02, y = 0.02)
SEASON_TITLE_MODE <- "none"
SEASON_LABEL_SIZE <- 30      
SEASON_LABEL_PAD  <- c(x = 0.6, y = 0.4)   

FONT_FAMILY <- "Times New Roman"

season_of_month <- function(m) {
  dplyr::case_when(
    m %in% c(3, 4, 5)   ~ "Spring",
    m %in% c(6, 7, 8)   ~ "Summer",
    m %in% c(9, 10, 11) ~ "Autumn",
    TRUE                ~ "Winter"
  )
}

format_lon <- function(x) {
  x <- round(x)
  ifelse(x == 0, "0°", paste0(abs(x), "°", ifelse(x < 0, "W", "E")))
}

format_lat <- function(y) {
  y <- round(y)
  ifelse(y == 0, "0°", paste0(abs(y), "°", ifelse(y < 0, "S", "N")))
}

coord_laea <- function() {
  coord_sf(crs         = TARGET_CRS,
           default_crs = sf::st_crs(4326),
           datum       = sf::st_crs(4326),
           xlim        = WIN$lon,
           ylim        = WIN$lat,
           lims_method = "box",
           expand      = FALSE)
}

bbox_ll <- function(geom_list) {
  bbox_of <- function(x) {
    x <- x[!sf::st_is_empty(x), ]
    if (nrow(x) == 0) return(NULL)
    sf::st_bbox(sf::st_transform(x, 4326))
  }
  bbox_of(geom_list$rivers) %||% bbox_of(geom_list$boundary)
}

set_window <- function(geom_list) {
  bb <- bbox_ll(geom_list)

  if (identical(EXTENT_MODE, "auto")) {
    lon <- c(floor(as.numeric(bb[["xmin"]]) - PAD_DEG),
             ceiling(as.numeric(bb[["xmax"]]) + PAD_DEG))
    lat <- c(floor(as.numeric(bb[["ymin"]]) - PAD_DEG),
             ceiling(as.numeric(bb[["ymax"]]) + PAD_DEG))
    WIN <<- list(lon = lon, lat = lat)
    cat("  window: auto    lon", paste(lon, collapse = " ~ "),
        " lat", paste(lat, collapse = " ~ "), "\n")
  } else {
    WIN <<- list(lon = MAP_LON, lat = MAP_LAT)
    cat("  window: manual  lon", paste(MAP_LON, collapse = " ~ "),
        " lat", paste(MAP_LAT, collapse = " ~ "), "\n")
  }

  ax <- max(as.numeric(bb[["xmin"]]), WIN$lon[1]) + SEASON_LABEL_PAD[["x"]]
  ay <- min(as.numeric(bb[["ymax"]]), WIN$lat[2]) - SEASON_LABEL_PAD[["y"]]
  ax <- min(ax, WIN$lon[2] - SEASON_LABEL_PAD[["x"]])   
  ay <- max(ay, WIN$lat[1] + SEASON_LABEL_PAD[["y"]])
  ANCHOR_LL <<- c(x = ax, y = ay)
  if (identical(SEASON_TITLE_MODE, "inside")) {
    cat(sprintf("  season title anchor: lon %.2f  lat %.2f\n",
                ANCHOR_LL[["x"]], ANCHOR_LL[["y"]]))
  }
  invisible(WIN)
}

ANCHOR_LL <- NULL

`%||%` <- function(a, b) if (is.null(a)) b else a

PT_PER_MM <- 72.27 / 25.4

compute_seg_means <- function(parquet_path) {
  if (!requireNamespace("lubridate", quietly = TRUE)) {
    stop("the lubridate package is required (lubridate::month() supplies the month inside arrow)")
  }

  ds   <- arrow::open_dataset(parquet_path)
  need <- c("seg_id_nat", "basin", "date", "Q_glo", "Q_pred", "Q_obs")
  miss <- setdiff(need, names(ds))
  if (length(miss) > 0) {
    stop("pred_all.parquet is missing columns: ", paste(miss, collapse = ", "))
  }

  cat("Reading:", parquet_path, "\n")
  base <- ds %>% dplyr::select(dplyr::all_of(need))

  annual <- base %>%
    dplyr::group_by(basin, seg_id_nat) %>%
    dplyr::summarise(
      Q_glo_Annual_Mean  = mean(Q_glo,  na.rm = TRUE),
      Q_pred_Annual_Mean = mean(Q_pred, na.rm = TRUE),
      Q_obs_Annual_Mean  = mean(Q_obs,  na.rm = TRUE)
    ) %>%
    dplyr::collect() %>%
    dplyr::ungroup() %>%
    dplyr::mutate(dplyr::across(dplyr::ends_with("_Annual_Mean"),
                                ~ ifelse(is.nan(.x), NA_real_, .x)))

  monthly <- base %>%
    dplyr::mutate(m = lubridate::month(date)) %>%
    dplyr::group_by(basin, seg_id_nat, m) %>%
    dplyr::summarise(
      Q_glo_m  = mean(Q_glo,  na.rm = TRUE),
      Q_pred_m = mean(Q_pred, na.rm = TRUE),
      Q_obs_m  = mean(Q_obs,  na.rm = TRUE)
    ) %>%
    dplyr::collect() %>%
    dplyr::ungroup()

  monthly <- monthly %>%
    dplyr::mutate(dplyr::across(dplyr::ends_with("_m"),
                                ~ ifelse(is.nan(.x), NA_real_, .x)))

  long <- monthly %>%
    tidyr::pivot_longer(
      cols          = c(Q_glo_m, Q_pred_m, Q_obs_m),
      names_to      = "var",
      values_to     = "q",
      names_pattern = "(Q_[a-z]+)_m"
    ) %>%
    dplyr::filter(!is.na(q))

  season_long <- long %>%
    dplyr::mutate(season = season_of_month(m)) %>%
    dplyr::group_by(basin, seg_id_nat, var, season) %>%
    dplyr::summarise(value = mean(q), .groups = "drop") %>%
    tidyr::pivot_wider(names_from = season, values_from = value)

  for (s in c("Spring", "Summer", "Autumn", "Winter")) {
    if (!s %in% names(season_long)) season_long[[s]] <- NA_real_
  }

  seasonal_wide <- season_long %>%
    tidyr::pivot_wider(
      id_cols     = c("basin", "seg_id_nat"),
      names_from  = var,
      values_from = c(Spring, Summer, Autumn, Winter),
      names_glue  = "{var}_{.value}"
    )

  means <- seasonal_wide %>%
    dplyr::full_join(annual, by = c("basin", "seg_id_nat")) %>%
    dplyr::mutate(basin      = as.character(basin),
                  seg_id_nat = as.character(seg_id_nat))

  vars  <- c("Q_glo", "Q_pred", "Q_obs")
  stats <- c("Annual_Mean", "Spring", "Summer", "Autumn", "Winter")
  want  <- c("seg_id_nat", "basin",
             as.vector(outer(vars, stats, function(v, s) paste(v, s, sep = "_"))))

  means %>%
    dplyr::select(dplyr::any_of(want), dplyr::everything()) %>%
    dplyr::arrange(seg_id_nat)
}

get_seg_means <- function() {
  if (file.exists(MEANS_CSV) && !FORCE_RECOMPUTE) {
    cat("Reuse existing means file:", MEANS_CSV, "\n")
    means <- readr::read_csv(MEANS_CSV, show_col_types = FALSE, progress = FALSE)
    means$seg_id_nat <- as.character(means$seg_id_nat)
    means$basin      <- as.character(means$basin)
    return(means)
  }

  dir.create(dirname(MEANS_CSV), recursive = TRUE, showWarnings = FALSE)

  cat("Force recompute: ignore the existing means table and aggregate from parquet again\n")
  cat("  parquet :", PARQUET_PATH,
      if (file.exists(PARQUET_PATH)) paste0("  (", format(file.mtime(PARQUET_PATH)), ")") else "",
      "\n")
  means <- compute_seg_means(PARQUET_PATH)

  readr::write_csv(means, MEANS_CSV)
  cat("Saved segment means:", MEANS_CSV, "\n")
  cat("  ", nrow(means), "segments,", dplyr::n_distinct(means$basin), "basins\n")
  cat("   with Q_glo_Annual_Mean: ", sum(!is.na(means$Q_glo_Annual_Mean)),
      " with Q_pred_Annual_Mean: ", sum(!is.na(means$Q_pred_Annual_Mean)), "\n")

  old_csv <- file.path(dirname(MEANS_CSV), "df_all_nonPhysical", basename(MEANS_CSV))
  if (file.exists(old_csv) && normalizePath(old_csv) != normalizePath(MEANS_CSV)) {
    tryCatch({
      old <- readr::read_csv(old_csv, show_col_types = FALSE, progress = FALSE) %>%
        dplyr::transmute(seg_id_nat = as.character(seg_id_nat),
                         old_pred = Q_pred_Annual_Mean, old_glo = Q_glo_Annual_Mean)
      cmp <- means %>%
        dplyr::transmute(seg_id_nat = as.character(seg_id_nat),
                         new_pred = Q_pred_Annual_Mean, new_glo = Q_glo_Annual_Mean) %>%
        dplyr::inner_join(old, by = "seg_id_nat")
      if (nrow(cmp) > 0) {
        rp <- log10(cmp$new_pred / cmp$old_pred)
        rg <- log10(cmp$new_glo  / cmp$old_glo)
        cat("  [archived table] shared segments: ", nrow(cmp), "\n")
        cat(sprintf("    Q_pred changed >10x: %.1f%%  (median ratio %.2f)\n",
                    100 * mean(abs(rp) > 1, na.rm = TRUE),
                    stats::median(10^rp, na.rm = TRUE)))
        cat(sprintf("    Q_glo  changed >10x: %.1f%%  (should stay near 0)\n",
                    100 * mean(abs(rg) > 1, na.rm = TRUE)))
      }
    }, error = function(e) cat("  [archived table] skipped: ", conditionMessage(e), "\n"))
  }

  means
}

load_geometry <- function() {
  boundary <- sf::st_read(BOUNDARY_SHP, quiet = TRUE)
  boundary <- sf::st_make_valid(boundary)
  boundary <- sf::st_transform(boundary, TARGET_CRS)
  boundary <- boundary[!sf::st_is_empty(boundary), ]

  rivers <- sf::st_read(RIVERS_SHP, quiet = TRUE)
  rivers <- sf::st_transform(rivers, TARGET_CRS)
  rivers <- rivers[!sf::st_is_empty(rivers), ]

  if (!"HYRIV_ID" %in% names(rivers)) {
    stop("the river network file has no HYRIV_ID field, so it cannot be joined to seg_id_nat")
  }
  rivers$HYRIV_ID <- as.character(rivers$HYRIV_ID)
  rivers <- dplyr::distinct(rivers, HYRIV_ID, .keep_all = TRUE)   

  label_src <- NULL
  if (identical(LABEL_FROM, "boundary")) {
    if (LABEL_COL %in% names(boundary)) {
      label_src <- boundary[, LABEL_COL]
      cat("  label source: base map", basename(BOUNDARY_SHP), "column", LABEL_COL, "\n")
    } else {
      cat("[warn] the base map has no", LABEL_COL, "field (existing columns:",
          paste(names(boundary), collapse = ", "), "), name labels skipped\n")
    }
  } else if (file.exists(LABEL_SHP)) {
    label_src <- sf::st_read(LABEL_SHP, quiet = TRUE)
    label_src <- label_src[!sf::st_is_empty(label_src), ]
    if (LABEL_COL %in% names(label_src)) {
      label_src <- label_src[, LABEL_COL]
      label_src <- sf::st_transform(label_src, TARGET_CRS)
      cat("  label source:", basename(LABEL_SHP), "column", LABEL_COL, "\n")
    } else {
      cat("[warn] the label file has no", LABEL_COL, "field (existing columns:",
          paste(names(label_src), collapse = ", "), "), name labels skipped\n")
      label_src <- NULL
    }
  } else {
    cat("[warn] label file not found: ", LABEL_SHP, "\n")
  }

  cat("Boundary:", nrow(boundary), "polygons | Rivers:", nrow(rivers), "segments",
      "| Label src:", if (is.null(label_src)) "none" else
        paste0(nrow(label_src), " features (", LABEL_FROM, ")"),
      "\n")
  list(boundary = boundary, rivers = rivers, label_src = label_src)
}

panel_poly <- function(n = 20) {
  xl <- WIN$lon; yl <- WIN$lat
  xx <- c(rep(xl[1], n), seq(xl[1], xl[2], length.out = n),
          rep(xl[2], n), seq(xl[2], xl[1], length.out = n))
  yy <- c(seq(yl[1], yl[2], length.out = n), rep(yl[2], n),
          seq(yl[2], yl[1], length.out = n), rep(yl[1], n))
  pts <- sf::st_sfc(sf::st_multipoint(cbind(xx, yy)), crs = 4326)
  co  <- sf::st_coordinates(sf::st_transform(pts, TARGET_CRS))
  sf::st_as_sfc(sf::st_bbox(c(xmin = min(co[, 1]), ymin = min(co[, 2]),
                              xmax = max(co[, 1]), ymax = max(co[, 2])),
                            crs = TARGET_CRS))
}

panel_left_top <- function(frac_x = 0.05, frac_y = 0.05) {
  bb <- sf::st_bbox(panel_poly())
  px <- as.numeric(bb[["xmin"]]) + frac_x * as.numeric(bb[["xmax"]] - bb[["xmin"]])
  py <- as.numeric(bb[["ymax"]]) - frac_y * as.numeric(bb[["ymax"]] - bb[["ymin"]])
  p  <- sf::st_sfc(sf::st_point(c(px, py)), crs = TARGET_CRS)
  ll <- sf::st_coordinates(sf::st_transform(p, 4326))
  c(x = ll[1, "X"], y = ll[1, "Y"])
}

season_label_pos <- function() {
  if (!is.null(ANCHOR_LL) && length(ANCHOR_LL) == 2 &&
      all(is.finite(ANCHOR_LL)) &&
      ANCHOR_LL[["x"]] >= WIN$lon[1] && ANCHOR_LL[["x"]] <= WIN$lon[2] &&
      ANCHOR_LL[["y"]] >= WIN$lat[1] && ANCHOR_LL[["y"]] <= WIN$lat[2]) {
    return(c(x = ANCHOR_LL[["x"]], y = ANCHOR_LL[["y"]]))
  }
  cat("  [warn] invalid season title anchor, falling back to the panel top left\n")
  panel_left_top()
}

panel_extent <- function() {
  bb <- sf::st_bbox(panel_poly())
  c(width  = as.numeric(bb[["xmax"]] - bb[["xmin"]]),
    height = as.numeric(bb[["ymax"]] - bb[["ymin"]]))
}

rect_pts <- function(cx, cy, w, h, ang_deg) {
  a  <- ang_deg * pi / 180
  ca <- cos(a); sa <- sin(a)
  gx <- c(seq(-w / 2, w / 2, length.out = 4), rep(-w / 2, 3),
          rep(w / 2, 3), seq(-w / 2, w / 2, length.out = 4))
  gy <- c(rep(-h / 2, 4), seq(-h / 2, h / 2, length.out = 3),
          seq(-h / 2, h / 2, length.out = 3), rep(h / 2, 4))
  cbind(cx + gx * ca - gy * sa, cy + gx * sa + gy * ca)
}

inside_frac <- function(pts, poly) {
  pg <- sf::st_sfc(lapply(seq_len(nrow(pts)),
                          function(k) sf::st_point(pts[k, ])),
                   crs = sf::st_crs(poly))
  fr <- tryCatch(mean(lengths(sf::st_within(pg, poly)) > 0),
                 error = function(e) 0)
  if (!is.finite(fr)) 0 else fr
}

coords_xy <- function(x) {
  m <- t(vapply(seq_along(x), function(k) {
    cc <- tryCatch(sf::st_coordinates(x[k]), error = function(e) NULL)
    if (is.null(cc) || nrow(cc) < 1) c(NA_real_, NA_real_)
    else c(cc[1, "X"], cc[1, "Y"])
  }, numeric(2)))
  colnames(m) <- c("X", "Y")
  m
}

line_tangent <- function(g, cx, cy) {
  co <- tryCatch(sf::st_coordinates(g)[, 1:2, drop = FALSE],
                 error = function(e) NULL)
  if (is.null(co) || nrow(co) < 2) return(0)
  dd <- (co[, 1] - cx)^2 + (co[, 2] - cy)^2
  i  <- which.min(dd)
  j  <- if (i < nrow(co)) i + 1L else i - 1L
  a  <- atan2(co[j, 2] - co[i, 2], co[j, 1] - co[i, 1]) * 180 / pi
  if (a >  90) a <- a - 180
  if (a < -90) a <- a + 180
  a
}

name_label_points <- function(label_src, col = LABEL_COL,
                              size_pt = NAME_LABEL_SIZE,
                              fig_w = ANNUAL_FIG$width,
                              fig_h = ANNUAL_FIG$height) {
  if (is.null(label_src) || nrow(label_src) == 0) return(NULL)

  cols <- names(label_src)
  if (!col %in% cols) {
    cand <- intersect(c("name", "NAME", "Name", "MAIN_RIV", "river_name"), cols)
    if (length(cand) == 0) {
      cat("  the label layer has no name field (existing columns:", paste(cols, collapse = ", "),
          "), name labels skipped\n")
      return(NULL)
    }
    col <- cand[1]
  }

  nm_all <- trimws(as.character(label_src[[col]]))
  if (isTRUE(NAME_LABEL_FIRST_ONLY)) nm_all <- trimws(sub(",.*$", "", nm_all))
  keep <- !is.na(nm_all) & nzchar(nm_all)
  if (length(NAME_LABELS_DROP) > 0) keep <- keep & !(nm_all %in% NAME_LABELS_DROP)
  keep[is.na(keep)] <- FALSE
  if (!any(keep)) {
    cat("  the ", col, " field of the label layer is empty, name labels skipped\n")
    return(NULL)
  }
  b  <- label_src[keep, ]
  nm <- nm_all[keep]
  n_raw <- length(nm)

  is_line <- all(sf::st_geometry_type(b) %in% c("LINESTRING", "MULTILINESTRING"))
  sz <- tryCatch(
    if (isTRUE(is_line)) as.numeric(sf::st_length(b)) else as.numeric(sf::st_area(b)),
    error = function(e) rep(NA_real_, length(nm)))
  if (length(sz) != length(nm)) sz <- rep(NA_real_, length(nm))
  sz[!is.finite(sz)] <- -1
  ord <- order(nm, -sz)
  b <- b[ord, ]; nm <- nm[ord]
  first <- !duplicated(nm)
  b  <- b[first, ]
  nm <- nm[first]
  n_uniq <- length(nm)
  if (n_uniq == 0) return(NULL)

  ext <- panel_extent()
  mm_per_pt  <- 25.4 / 72.27
  m_per_mm_x <- if (isTRUE(is.finite(ext[["width"]])))  ext[["width"]]  / (fig_w * 25.4 * PANEL_FRAC) else 1
  m_per_mm_y <- if (isTRUE(is.finite(ext[["height"]]))) ext[["height"]] / (fig_h * 25.4 * PANEL_FRAC) else 1
  txt_h_mm   <- size_pt * mm_per_pt * 1.25

  to_ll <- function(px, py) {
    p  <- sf::st_sfc(sf::st_point(c(px, py)), crs = TARGET_CRS)
    ll <- tryCatch(sf::st_coordinates(sf::st_transform(p, 4326)),
                   error = function(e) NULL)
    if (is.null(ll) || nrow(ll) < 1) return(c(NA_real_, NA_real_))
    c(ll[1, "X"], ll[1, "Y"])
  }

  geom_all <- sf::st_geometry(b)
  n_rot <- 0L; n_fail <- 0L; n_skip <- 0L; n_nudge <- 0L
  rows  <- vector("list", length(nm))

  for (i in seq_along(nm)) {
    g   <- geom_all[i]
    txt <- nm[i]
    if (isTRUE(NAME_LABEL_WRAP)) txt <- gsub(",", "\n", txt, fixed = TRUE)

    anchor <- tryCatch(suppressWarnings(sf::st_point_on_surface(g)),
                       error = function(e) suppressWarnings(sf::st_centroid(g)))
    xy <- coords_xy(anchor)
    if (!isTRUE(is.finite(xy[1, "X"])) || !isTRUE(is.finite(xy[1, "Y"]))) {
      n_skip <- n_skip + 1L
      next
    }
    cx <- xy[1, "X"]; cy <- xy[1, "Y"]

    if (length(NAME_LABEL_ANCHOR) > 0 && nm[i] %in% names(NAME_LABEL_ANCHOR)) {
      v  <- as.numeric(NAME_LABEL_ANCHOR[[nm[i]]])
      xy <- coords_xy(sf::st_transform(
        sf::st_sfc(sf::st_point(c(v[1], v[2])), crs = 4326), TARGET_CRS))
      if (isTRUE(is.finite(xy[1, "X"])) && isTRUE(is.finite(xy[1, "Y"]))) {
        cx <- xy[1, "X"]; cy <- xy[1, "Y"]
      }
    }
    extra_ang <- 0
    if (length(NAME_LABEL_NUDGE) > 0) {
      cur <- to_ll(cx, cy)
      for (k in names(NAME_LABEL_NUDGE)) {
        if (!isTRUE(grepl(k, nm[i], fixed = TRUE))) next
        v  <- as.numeric(NAME_LABEL_NUDGE[[k]])
        if (length(v) >= 3 && isTRUE(is.finite(v[3]))) extra_ang <- v[3]
        nx <- cur[1] + v[1]; ny <- cur[2] + v[2]
        if (!isTRUE(is.finite(nx)) || !isTRUE(is.finite(ny))) next
        xy <- coords_xy(sf::st_transform(
          sf::st_sfc(sf::st_point(c(nx, ny)), crs = 4326), TARGET_CRS))
        if (isTRUE(is.finite(xy[1, "X"])) && isTRUE(is.finite(xy[1, "Y"]))) {
          cx <- xy[1, "X"]; cy <- xy[1, "Y"]; cur <- c(nx, ny)
          n_nudge <- n_nudge + 1L
        }
      }
    }

    ln  <- strsplit(txt, "\n", fixed = TRUE)[[1]]
    w_m <- max(nchar(ln, type = "width"), 1) *
      size_pt * mm_per_pt * TEXT_CHAR_W_RATIO * m_per_mm_x
    h_m <- max(length(ln), 1) * txt_h_mm * m_per_mm_y

    box <- g
    if (isTRUE(is_line)) {
      box2 <- tryCatch(suppressWarnings(sf::st_buffer(g, dist = h_m * 0.6)),
                       error = function(e) NULL)
      if (!is.null(box2) && length(box2) > 0) box <- box2
    }

    cand <- c(0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75, 90)
    if (isTRUE(is_line)) cand <- c(cand, line_tangent(g, cx, cy))
    co <- tryCatch(sf::st_coordinates(g)[, 1:2, drop = FALSE],
                   error = function(e) NULL)
    if (!is.null(co) && nrow(co) >= 3) {
      pca <- tryCatch({
        v <- stats::prcomp(co, center = TRUE, scale. = FALSE)$rotation[, 1]
        ((atan2(v[2], v[1]) * 180 / pi + 90) %% 180) - 90
      }, error = function(e) 0)
      cand <- c(cand, pca)
    }

    best_ang <- 0; best_ok <- FALSE; best_frac <- -1
    for (a in cand) {
      if (!isTRUE(is.finite(a))) next
      fr <- inside_frac(rect_pts(cx, cy, w_m, h_m, a), box)
      if (isTRUE(fr >= 0.999)) {
        if (!isTRUE(best_ok) || abs(a) < abs(best_ang)) {
          best_ok <- TRUE; best_ang <- a
        }
      } else if (!isTRUE(best_ok) && isTRUE(fr > best_frac)) {
        best_frac <- fr; best_ang <- a
      }
    }
    if (!isTRUE(best_ok)) n_fail <- n_fail + 1L
    if (!isTRUE(NAME_LABEL_ROTATE)) best_ang <- 0
    best_ang <- best_ang - extra_ang        
    if (isTRUE(abs(best_ang) > 0.5)) n_rot <- n_rot + 1L

    llo <- to_ll(cx, cy)
    rows[[i]] <- data.frame(name = nm[i], label = txt,
                            lon = llo[1], lat = llo[2], angle = best_ang,
                            stringsAsFactors = FALSE)
  }

  rows <- rows[!vapply(rows, is.null, logical(1))]
  if (length(rows) == 0) {
    cat("  no usable labels (no valid coordinates at all)\n")
    return(NULL)
  }
  out <- do.call(rbind, rows)

  cat("  labels:", nrow(out), "| rotated", n_rot, "|",
      if (n_fail > 0) paste0(" ", n_fail, " did not fit (best angle kept)")
      else " all fit",
      if (n_skip > 0) paste0(" | skipped ", n_skip, " invalid geometries") else "",
      if (n_nudge > 0) paste0(" | ", n_nudge, " manual nudges") else "",
      " (", n_uniq, " names / ", n_raw, " features)\n", sep = "")

  bb <- sf::st_bbox(panel_poly())
  dx <- as.numeric(bb[["xmax"]] - bb[["xmin"]])
  dy <- as.numeric(bb[["ymax"]] - bb[["ymin"]])
  xr <- c(as.numeric(bb[["xmin"]]) + NAME_LABEL_EDGE_PAD[["x"]] * dx,
          as.numeric(bb[["xmax"]]) - NAME_LABEL_EDGE_PAD[["x"]] * dx)
  yr <- c(as.numeric(bb[["ymin"]]) + NAME_LABEL_EDGE_PAD[["y"]] * dy,
          as.numeric(bb[["ymax"]]) - NAME_LABEL_EDGE_PAD[["y"]] * dy)
  pxy <- coords_xy(sf::st_transform(
    sf::st_sfc(lapply(seq_len(nrow(out)), function(k)
      sf::st_point(c(out$lon[k], out$lat[k]))), crs = 4326), TARGET_CRS))
  if (nrow(pxy) == nrow(out)) {
    moved <- pxy[, "X"] < xr[1] | pxy[, "X"] > xr[2] |
             pxy[, "Y"] < yr[1] | pxy[, "Y"] > yr[2]
    moved[is.na(moved)] <- FALSE
    if (any(moved)) {
      pxy[, "X"] <- pmin(pmax(pxy[, "X"], xr[1]), xr[2])
      pxy[, "Y"] <- pmin(pmax(pxy[, "Y"], yr[1]), yr[2])
      back <- coords_xy(sf::st_transform(
        sf::st_sfc(lapply(seq_len(nrow(pxy)), function(k)
          sf::st_point(c(pxy[k, "X"], pxy[k, "Y"]))), crs = TARGET_CRS), 4326))
      out$lon <- back[, "X"]; out$lat <- back[, "Y"]
      cat("  ", sum(moved), " label points touched the edge and were moved inwards\n")
    }
  }

  bad <- !is.finite(out$lon) | !is.finite(out$lat) | !is.finite(out$angle) |
    is.na(out$label) | !nzchar(out$label)
  bad[is.na(bad)] <- TRUE
  if (any(bad)) {
    cat("  [warn]", sum(bad), " labels were invalid and dropped\n")
    out <- out[!bad, , drop = FALSE]
  }

  if (nrow(out) > 0) {
    tab <- out[, c("name", "lon", "lat", "angle")]
    tab$lon   <- round(tab$lon, 2)
    tab$lat   <- round(tab$lat, 2)
    tab$angle <- round(tab$angle, 0)
    names(tab)[names(tab) == "angle"] <- "ang"
    cat("  label points (first 40):\n")
    print(as.data.frame(utils::head(tab, 40)), row.names = FALSE)
  }

  out
}

.LABEL_CACHE <- new.env(parent = emptyenv())
name_labels <- function(label_src, size_pt, fig_w, fig_h) {
  if (is.null(label_src)) return(NULL)
  key <- sprintf("%s|%s|%s", size_pt, fig_w, fig_h)
  hit <- .LABEL_CACHE[[key]]
  if (!is.null(hit)) return(hit)
  out <- name_label_points(label_src, size_pt = size_pt, fig_w = fig_w, fig_h = fig_h)
  if (!is.null(out)) .LABEL_CACHE[[key]] <- out
  out
}

add_name_labels <- function(p, lbl, size_pt = NAME_LABEL_SIZE) {
  if (is.null(lbl) || nrow(lbl) == 0) return(p)
  lbl <- lbl[is.finite(lbl$lon) & is.finite(lbl$lat) &
             is.finite(lbl$angle) & !is.na(lbl$label), , drop = FALSE]
  if (nrow(lbl) == 0) return(p)
  for (a in sort(unique(round(lbl$angle, 2)))) {
    sub <- lbl[abs(lbl$angle - a) < 0.01, , drop = FALSE]
    if (nrow(sub) == 0) next
    p <- p + geom_text(
      data = sub, aes(x = lon, y = lat, label = label),
      angle = a, size = size_pt / PT_PER_MM,
      fontface = "bold", colour = "black", family = FONT_FAMILY,
      lineheight = 0.95, na.rm = TRUE
    )
  }
  p
}

prepare_river_values <- function(means, rivers, value_col, breaks) {
  if (!value_col %in% names(means)) {
    cat("  missing column:", value_col, "\n")
    return(NULL)
  }

  d <- means[, c("seg_id_nat", value_col), drop = FALSE]
  names(d) <- c("seg_id_nat", "value")
  d <- d %>%
    dplyr::mutate(value = as.numeric(value)) %>%
    dplyr::filter(!is.na(value), value > 0)          
  if (nrow(d) == 0) return(NULL)

  if (CLAMP_ABOVE_MAX) d$value <- pmin(d$value, max(breaks))

  d$category <- cut(d$value,
                    breaks        = breaks,
                    labels        = FALSE,
                    include.lowest = TRUE,
                    right         = FALSE)
  d <- d %>% dplyr::filter(!is.na(category))
  if (nrow(d) == 0) return(NULL)

  merged <- rivers %>%
    dplyr::inner_join(d, by = c("HYRIV_ID" = "seg_id_nat"))
  if (nrow(merged) == 0) return(NULL)
  merged
}

class_widths <- function(n = length(BAND_COLORS)) {
  if (!WIDTH_BY_FLOW) return(rep(WIDTH_FIXED, n))
  seq(WIDTH_RANGE[1], WIDTH_RANGE[2], length.out = n)
}

guide_stepped <- function(horizontal = FALSE) {
  n <- length(BAND_COLORS)
  guide_legend(
    direction      = if (horizontal) "horizontal" else "vertical",
    nrow           = if (horizontal) 1 else NULL,
    byrow          = TRUE,
    title.position = "top",
    title.hjust    = 0,
    override.aes   = list(linewidth = class_widths(n))
  )
}

guide_vertical <- function() {
  guide_coloursteps(
    barwidth      = unit(1.1, "cm"),
    barheight     = unit(15, "cm"),
    title.position = "right",
    title.vjust   = 0.5,
    title.hjust   = 0.5,
    ticks.colour  = "black",
    ticks.linewidth = 0.8,
    frame.colour  = "black",
    frame.linewidth = 0.8,
    label.position = "right",
    label.hjust   = 0,
    show.limits   = TRUE,
    even.steps    = TRUE
  )
}

guide_horizontal <- function() {
  guide_coloursteps(
    direction      = "horizontal",
    barwidth       = unit(30, "cm"),
    barheight      = unit(1.1, "cm"),
    title.position = "bottom",
    title.hjust    = 0.5,
    title.vjust    = 1,
    ticks.colour   = "black",
    ticks.linewidth = 0.8,
    frame.colour   = "black",
    frame.linewidth = 0.8,
    label.position = "bottom",
    label.vjust    = 1,
    show.limits    = TRUE,
    even.steps     = TRUE
  )
}

river_aes <- function() {
  if (identical(LEGEND_STYLE, "discrete")) {
    ggplot2::aes(color = factor(category), linewidth = factor(category))
  } else {
    ggplot2::aes(color = category, linewidth = category)
  }
}

river_scales <- function(breaks, name, horizontal = FALSE) {
  n <- length(BAND_COLORS)
  if (length(breaks) != n + 1) {
    stop("number of breaks (", length(breaks), ") must equal the number of colours + 1 (", n + 1, ")")
  }
  widths <- class_widths(n)

  if (identical(LEGEND_STYLE, "discrete")) {
    lv  <- as.character(seq_len(n))
    lab <- paste0(breaks[-(n + 1)], "-", breaks[-1])
    list(
      scale_color_manual(values = stats::setNames(BAND_COLORS, lv), breaks = lv,
                         labels = lab, name = name, na.value = "transparent",
                         guide = guide_stepped(horizontal)),
      scale_linewidth_manual(values = stats::setNames(widths, lv), breaks = lv,
                             name = name, guide = "none")
    )
  } else {
    list(
      scale_color_stepsn(colors = BAND_COLORS, values = seq(0, 1, length.out = n),
                         breaks = seq(1, n + 1), limits = c(1, n + 1),
                         labels = as.character(breaks), name = name,
                         na.value = "transparent",
                         guide = if (horizontal) guide_horizontal() else guide_vertical()),
      scale_linewidth(range = WIDTH_RANGE, guide = "none")
    )
  }
}

theme_map <- function() {
  theme_minimal(base_family = FONT_FAMILY) +
    theme(
      panel.background = element_rect(fill = "white", color = NA),
      plot.background  = element_rect(fill = "white", color = NA),
      panel.grid.major = element_line(color = "grey78", linewidth = 0.3),
      panel.grid.minor = element_blank(),
      panel.border     = element_rect(fill = NA, color = "black", linewidth = 0.7),
      axis.text        = element_text(size = 20, color = "black"),
      axis.title.x     = element_text(size = 24, face = "bold", margin = margin(t = 8)),
      axis.title.y     = element_text(size = 24, face = "bold", angle = 90, vjust = 0.5),
      axis.ticks       = element_line(color = "black", linewidth = 0.4),
      axis.ticks.length = unit(2, "pt"),
      strip.text       = element_blank(),
      strip.background = element_blank(),
      legend.position  = "none",
      plot.margin      = margin(10, 12, 10, 10),
      text             = element_text(family = FONT_FAMILY)
    )
}

plot_annual_map <- function(means, geom_list, metric) {
  col_name <- paste0(metric$var, "_Annual_Mean")
  if (!col_name %in% names(means) || all(is.na(means[[col_name]]))) {
    cat("Skip annual", metric$var, "(no values)\n")
    return(NULL)
  }

  merged <- prepare_river_values(means, geom_list$rivers, col_name, ANNUAL_BREAKS)
  if (is.null(merged)) {
    cat("Skip annual", metric$var, "(nothing to plot)\n")
    return(NULL)
  }
  cat("Annual", metric$var, ":", nrow(merged), "segments\n")

  p <- ggplot() +
    geom_sf(data = geom_list$boundary, fill = "white", color = NA, alpha = 0.85) +
    geom_sf(data = merged, river_aes(), key_glyph = ggplot2::draw_key_path) +
    river_scales(ANNUAL_BREAKS, metric$name, horizontal = FALSE) +
    geom_sf(data = geom_list$boundary, fill = NA, color = "grey60", linewidth = 0.45)

  if (SHOW_NAME_LABELS) {
    lbl <- tryCatch(
      name_labels(geom_list$label_src, NAME_LABEL_SIZE,
                  ANNUAL_FIG$width, ANNUAL_FIG$height),
      error = function(e) {
        cat("  !! name labels failed (the map is still written): ", conditionMessage(e), "\n")
        NULL
      })
    p <- add_name_labels(p, lbl, NAME_LABEL_SIZE)
  }

  p +
    coord_laea() +
    scale_x_continuous(breaks = GRATICULE_LON, labels = format_lon) +
    scale_y_continuous(breaks = GRATICULE_LAT, labels = format_lat) +
    labs(x = "Longitude", y = "Latitude") +
    theme_map() +
    theme(
      legend.position = "right",
      legend.title    = if (identical(LEGEND_STYLE, "blocks")) {
        element_text(size = 24, face = "bold", angle = 90, vjust = 0.5, hjust = 0.5)
      } else {
        element_text(size = 22, face = "bold")
      },
      legend.text     = element_text(size = 18),
      plot.margin     = margin(10, 12, 10, 10)
    )
}

plot_seasonal_combined <- function(means, geom_list, metric) {
  seasons <- c("Spring", "Summer", "Autumn", "Winter")

  parts <- list()
  for (s in seasons) {
    col_name <- paste0(metric$var, "_", s)

    if (!col_name %in% names(means)) {
      cat("  [", s, "] the means table has no column ", col_name, " -> panel skipped\n")
      next
    }
    v <- suppressWarnings(as.numeric(means[[col_name]]))
    cat(sprintf("  [%s] %s: %d non-NA, %d above zero\n",
                s, col_name, sum(!is.na(v)), sum(v > 0, na.rm = TRUE)))

    d <- prepare_river_values(means, geom_list$rivers, col_name, SEASONAL_BREAKS)
    if (is.null(d)) {
      cat("  [", s, "] nothing to draw after classing (all NA, all <=0, no network match) -> skipped\n")
      next
    }

    d$season <- factor(s, levels = seasons)
    parts[[s]] <- d
    cat("  [", s, "] matched segments: ", nrow(d),
        " class range: ", paste(range(d$category), collapse = "-"), "\n")
  }

  if (length(parts) == 0) {
    cat("!! seasonal", metric$var, ": no season has a drawable segment, whole figure skipped\n")
    return(NULL)
  }
  if (length(parts) < length(seasons)) {
    cat("  note: only ", paste(names(parts), collapse = ", "),
        " has data, the other seasons get no panel\n")
  }

  merged <- do.call(rbind, parts)
  cat("Seasonal", metric$var, ":", nrow(merged), "segments\n")

  lbl <- NULL
  if (SHOW_NAME_LABELS_SEASONAL) {
    lbl <- tryCatch(
      name_labels(geom_list$label_src, NAME_LABEL_SIZE - 3,
                  SEASONAL_FIG$width, SEASONAL_FIG$height),
      error = function(e) {
        cat("  !! name labels failed (the map is still written): ", conditionMessage(e), "\n")
        NULL
      })
  }

  tmode  <- match.arg(SEASON_TITLE_MODE, c("none", "inside", "strip"))
  lab_df <- NULL
  if (identical(tmode, "inside")) {
    spos <- season_label_pos()
    lab_df <- data.frame(season = factor(seasons, levels = seasons),
                         x      = spos[["x"]],
                         y      = spos[["y"]],
                         label  = seasons)
    cat(sprintf("  season label anchor: lon %.2f  lat %.2f\n", spos[["x"]], spos[["y"]]))
  }

  fs <- SEASONAL_FONT_SCALE

  strip_el <- if (identical(tmode, "strip")) {
    element_text(family = FONT_FAMILY, face = "bold",
                 size = round(SEASON_LABEL_SIZE * 0.62), hjust = 0,
                 margin = margin(l = 2, b = 2))
  } else {
    element_blank()
  }

  p <- ggplot() +
    geom_sf(data = geom_list$boundary, fill = "white", color = NA, alpha = 0.85) +
    geom_sf(data = merged, river_aes(), key_glyph = ggplot2::draw_key_path) +
    river_scales(SEASONAL_BREAKS, metric$name, horizontal = TRUE) +
    geom_sf(data = geom_list$boundary, fill = NA, color = "grey80", linewidth = 0.4) +
    facet_wrap(~ season, nrow = 2) +
    coord_laea() +
    scale_x_continuous(breaks = GRATICULE_LON, labels = format_lon) +
    scale_y_continuous(breaks = GRATICULE_LAT, labels = format_lat) +
    labs(x = "Longitude", y = "Latitude") +
    theme_map() +
    theme(
      strip.text       = strip_el,
      strip.background = element_blank(),
      axis.text        = element_text(size = round(20 * fs), color = "black"),
      axis.title.x     = element_text(size = round(24 * fs), face = "bold",
                                      margin = margin(t = 8)),
      axis.title.y     = element_text(size = round(24 * fs), face = "bold",
                                      angle = 90, vjust = 0.5),
      legend.position  = "bottom",
      legend.box.margin = margin(t = 6, b = 10),
      legend.title     = element_text(size = round(24 * fs), face = "bold"),
      legend.text      = element_text(size = round(18 * fs)),
      legend.key.width  = unit(1.8, "cm"),
      legend.key.height = unit(0.6, "cm"),
      panel.spacing    = unit(0.9, "cm"),
      plot.margin      = margin(10, 15, 5, 10)
    )

  if (!is.null(lab_df)) {
    p <- p + geom_text(data = lab_df, aes(x = x, y = y, label = label),
                       inherit.aes = FALSE,
                       family = FONT_FAMILY, fontface = "bold",
                       size = round(SEASON_LABEL_SIZE * fs) / PT_PER_MM,
                       hjust = 0, vjust = 1, color = "black", na.rm = TRUE)
  }

  p <- add_name_labels(p, lbl, NAME_LABEL_SIZE - 3)

  p
}

save_fig <- function(plot, path, w, h, dpi) {
  if (file.exists(path)) {
    unlink(path)
    if (file.exists(path)) {
      cat("!! cannot delete the old file (it may be open in an image viewer): ", path, "\n",
          "   close that PNG and run again\n", sep = "")
      return(FALSE)
    }
  }
  ok <- tryCatch({
    ggsave(path, plot, width = w, height = h, dpi = dpi, bg = "white")
    TRUE
  }, error = function(e) {
    cat("!! save failed: ", path, "\n   reason: ", conditionMessage(e),
        "\n   (most likely the PNG is open somewhere; close it and run again)\n", sep = "")
    FALSE
  })
  if (isTRUE(ok) && file.exists(path)) {
    cat(sprintf("Saved: %s  (%.0f KB, %s)\n", path,
                file.size(path) / 1024, format(file.mtime(path), "%H:%M:%S")))
  }
  isTRUE(ok)
}

main <- function() {
  dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)

  means <- get_seg_means()
  cat("Mean table:", nrow(means), "segments\n")

  geom_list <- load_geometry()
  set_window(geom_list)
  cat("  palette:", PALETTE, " | legend:", LEGEND_STYLE,
      " | width by flow:", WIDTH_BY_FLOW,
      if (WIDTH_BY_FLOW) paste0("(", WIDTH_RANGE[1], "~", WIDTH_RANGE[2], " mm)") else "", "\n")
  cat("Graticule: lon =", paste(GRATICULE_LON, collapse = ", "),
      "| lat =", paste(GRATICULE_LAT, collapse = ", "), "\n")

  written <- character(0)
  for (metric in METRICS) {
    cat("\n============", metric$var, "============\n")

    p_annual <- tryCatch(plot_annual_map(means, geom_list, metric),
                         error = function(e) {
                           cat("!! annual map build failed: ", conditionMessage(e), "\n")
                           cl <- conditionCall(e)
                           if (!is.null(cl)) cat("   call: ", paste(deparse(cl), collapse = " "), "\n")
                           NULL
                         })
    if (!is.null(p_annual)) {
      f <- file.path(OUTPUT_DIR, paste0(metric$prefix, "_Annual_Mean.png"))
      if (isTRUE(save_fig(p_annual, f, ANNUAL_FIG$width, ANNUAL_FIG$height, ANNUAL_FIG$dpi))) {
        written <- c(written, f)
      }
    }

    p_seasonal <- tryCatch(plot_seasonal_combined(means, geom_list, metric),
                           error = function(e) {
                             cat("!! seasonal figure build failed: ", conditionMessage(e), "\n")
                             cl <- conditionCall(e)
                             if (!is.null(cl)) cat("   call: ", paste(deparse(cl), collapse = " "), "\n")
                             NULL
                           })
    if (!is.null(p_seasonal)) {
      f <- file.path(OUTPUT_DIR, paste0(metric$prefix, "_Seasonal_Combined.png"))
      if (isTRUE(save_fig(p_seasonal, f, SEASONAL_FIG$width, SEASONAL_FIG$height,
                          SEASONAL_FIG$dpi))) {
        written <- c(written, f)
      }
    }
  }

  cat("\n[output check]\n")
  for (mtr in METRICS) {
    for (suffix in c("_Annual_Mean.png", "_Seasonal_Combined.png")) {
      f <- file.path(OUTPUT_DIR, paste0(mtr$prefix, suffix))
      if (!file.exists(f)) {
        cat("  missing ", basename(f), "\n", sep = "")
      } else if (f %in% written) {
        cat(sprintf("  updated %-34s %s\n", basename(f), format(file.mtime(f), "%Y-%m-%d %H:%M:%S")))
      } else {
        cat(sprintf("  not updated %-34s %s (stale file, check the !! errors above)\n",
                    basename(f), format(file.mtime(f), "%Y-%m-%d %H:%M:%S")))
      }
    }
  }

  cat("\nAll done. Output dir:", OUTPUT_DIR, "\n")
}

main()
